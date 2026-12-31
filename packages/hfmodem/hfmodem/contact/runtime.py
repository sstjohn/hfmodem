# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

"""The same supervised loop on computer audio, recordings, and an RTS-keyed rig."""
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import queue
import re
import threading
import time
import wave
import warnings

import numpy as np
from scipy.io import wavfile

from hfmodem.contact.exchange import Contact
from hfmodem.contact.language import Language
from hfmodem.core import audio_copy, levels, quiet, rates
from hfmodem.core.audio import host_api_name, playback_callback, timestamp_limitation
from hfmodem.core.devices import find_device
from hfmodem.core.regulatory import Emission
from hfmodem.station.freedv_reporter import HamDV
from hfmodem.core.recording import ContactBoundaries, RecordingSession, resolve_recording
from hfhost.waits import wait_until
from .audio import BLOCK, PLAYBACK_LATENCY_S, RATE, Segmenter, resample
from .digital_voice import DIGITAL, net_paths
from .waveforms import select_waveform
from .facts import facts_from
from .txmark import Tag, LLMMark


def utc():
    return datetime.now(timezone.utc).isoformat()


def write_wav(path, audio, rate=RATE):
    audio = np.asarray(audio)
    with wave.open(str(path), 'wb') as stream:
        stream.setnchannels(1)
        stream.setsampwidth(2)
        stream.setframerate(rate)
        stream.writeframes((np.clip(audio, -1, 1) * 32767).astype('<i2').tobytes())


def read_wav(path):
    with warnings.catch_warnings():
        # libsndfile FLOAT WAVs carry a PEAK/fact chunk; scipy reads the PCM but
        # warns about that harmless metadata, which would overwrite the terminal.
        warnings.simplefilter('ignore', wavfile.WavFileWarning)
        rate, audio = wavfile.read(path)
    if np.issubdtype(audio.dtype, np.integer):
        audio = audio.astype(np.float32) / max(abs(np.iinfo(audio.dtype).min), np.iinfo(audio.dtype).max)
    else:
        audio = audio.astype(np.float32)
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    return audio, rate


def pcm_device(name, direction):
    # Defaults are only allowed in computer test mode, whose callers pass None.
    return None if name is None or name == '' else find_device(name, direction, required=True)


CAPTURE_LATENCY_S = .3


class SpeechEar:
    """Overs by the sound of speech, and of silence after it."""

    signal = None

    def __init__(self, session):
        self.session = session
        voice, waveform = session.cfg.voice, session.waveform
        self.speech, self.threshold, self.receiving = session.speech, voice.vad_threshold, False
        self.segmenter = Segmenter(voice.vad_threshold, waveform.silence_s(voice.silence_s),
                                   voice.preroll_s, session.receive_max_over_s)
        self.chain = waveform.receive_chain()

    def feed(self, audio, own, at):
        probability = self.speech.request('vad', audio=self.chain.block(audio).tolist())['probability']
        if probability >= self.threshold and not own:
            self.receiving = True
        segment = self.segmenter.feed(audio, probability, own, at)
        if segment is None:
            return []
        self.receiving = False
        return [segment]

    def finish(self):
        segment = self.segmenter.finish()
        return [] if segment is None else [segment]

    @property
    def duration(self):
        return len(self.segmenter.active) * BLOCK / RATE

    def section(self, seconds):
        items = self.segmenter.active[-round(seconds * RATE / BLOCK):]
        start = self.duration - len(items) * BLOCK / RATE
        chain = self.session.waveform.receive_chain()
        return lambda: (start, chain.block(np.concatenate([a for a, _, _ in items])))


@dataclass
class Turn:
    utc: str
    mode: str
    call: str = ''
    signal: dict | None = None
    text: str = ''
    sent: bool = False
    cancelled: bool = False
    sections: int = 0


def _trusted(result):
    # Words made up from noise score under .4; weak speech that can be followed, over .5.
    if result.get('probability', 1.) < .4:
        return dict(result, text='', words=[])
    return result


def _join(before, after):
    left, right = before.split(), after.split()
    def normalized(words):
        return [re.sub(r'\W', '', word).casefold() for word in words]
    for n in range(min(12, len(left), len(right)), 0, -1):
        if normalized(left[-n:]) == normalized(right[:n]):
            return ' '.join(left + right[n:])
    return ' '.join(left + right)


class Running:
    """One disposable reading, with a second on either side of each join."""

    def __init__(self, mode):
        self.turn = Turn(utc(), mode)
        self.through = 0.
        self.check = 3.

    def read(self, section, speech, own_call, partner):
        piece = section()
        if piece is None:
            return
        start, values = piece
        digital = values.ndim == 2
        rows = values if digital else values[:len(values) // 160 * 160].reshape(-1, 160)
        if len(rows) < 100:
            return
        power = np.mean(10 ** rows if digital else rows ** 2, axis=1)
        # Look for a quarter second well below the syllable peaks.
        quiet = power < .025 * np.percentile(power, 95)
        pauses = np.flatnonzero(np.convolve(quiet.astype(int), np.ones(25), 'valid') == 25) + 12
        first = max(0, round((self.through - start) * 100))
        pauses = pauses[(pauses >= first + 180) & (pauses <= len(rows) - 25)]
        if len(pauses):
            cut = pauses[-1]
        elif len(rows) - first >= 900:
            cut = len(rows) - 75
        else:
            return
        end = min(len(rows), cut + 75)
        sound = (dict(spectrum=np.round(rows[:end], 2).tolist()) if digital else
                 dict(audio=rows[:end].ravel().tolist(), rate=16000))
        result = _trusted(speech.request('transcribe', **sound, own_call=own_call, partner=partner))
        text = result['text']
        if words := result.get('words'):
            text = ' '.join(w['word'].strip() for w in words
                            if first <= 50 * (w['start'] + w['end']) < cut)
        before = self.turn.text
        if start > self.through + .5 and before:
            before += ' …'
        self.turn.text = ' '.join(filter(None, (before, text))) if words else _join(before, text)
        self.turn.sections += 1
        self.through = start + cut / 100


class Session:
    #: Seconds an approved over may wait for the frequency before it has to be approved again.
    APPROVAL_S = 10.

    def __init__(self, cfg, directory, *, test=False, replay=None, input_device=None,
                 output_device=None, preview_device=None, dial_hz=None, monitor=False, simulation=None, waveform="voice", cw_wpm=20., cw_tone=700., watermark=None, watermark_key=None, tx_mark=None, recording_selection=None):
        if simulation is not None and (not test or replay or monitor):
            raise ValueError('Automatic replies are available only in computer-audio test mode.')
        if watermark and (not test or replay or monitor or waveform != 'voice'):
            raise ValueError('Watermarking is available only in voice computer-audio test mode.')
        if watermark_key is not None and (not (watermark or (tx_mark and tx_mark.mode != 'off'))
                                         or not isinstance(watermark_key, bytes) or len(watermark_key) != 32):
            raise ValueError('A shared 32-byte selection key requires an enabled watermark')
        self.watermark_key = watermark_key
        self.tx_mark = tx_mark or Tag()
        if self.tx_mark.mode != 'off' and (not test or replay or monitor or watermark):
            raise ValueError('Transmission marks are available in computer tests; choose one marking method')
        self.watermark_name, self.watermark_encoder = watermark, None
        self.mark_codec = None
        self.cfg, self.directory = cfg, Path(directory)
        self.test, self.replay, self.monitor = test, replay, monitor
        self.simulation = simulation
        self.waveform = select_waveform(waveform, cw_wpm, cw_tone)
        self.codec = self.waveform.codec
        self.receive_max_over_s = max(cfg.voice.max_over_s, 120) if waveform == 'cw' else cfg.voice.max_over_s
        if waveform in DIGITAL:
            self.receive_max_over_s = max(cfg.voice.max_over_s, 240)
        if waveform == 'cw' and test:
            self.receive_max_over_s = max(self.receive_max_over_s, 190)
        self.input_device, self.output_device = input_device, output_device
        self.preview_device = preview_device
        self.audio_ready = False
        self.radio_check = None
        self.tx_power_w = cfg.declared_power_w
        self.receive_failure = None
        self.dial_hz = dial_hz
        self.reporters = {}
        self.spots = None
        self._reported = None
        self.tune_radio = self.filters = self.rx_filter = None
        self.heard_modes = {}
        self.last_heard_mode = self.last_sent_mode = None
        self.speaker_mode = None
        self.draft_mode = self.send_mode = waveform
        self._tuning = threading.Lock()
        self._tuned_at = 0.
        self.contact = Contact(cfg.station.mycall.upper())
        self.facts = facts_from(cfg)
        self.events, self.blocks = queue.Queue(), queue.Queue(maxsize=1800)
        self.stop, self.output_done = threading.Event(), threading.Event()
        self.receiver = None
        self.speakers = None
        self.conversation = []
        self.running = None
        self._reader = ThreadPoolExecutor(max_workers=1, thread_name_prefix='voice-words')
        self._reading = self._final = None
        self.capture = self.output = self.rig = self.speech = self.language = None
        self._capture_stamps = True
        self.thread = None
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix='voice-draft')
        self.pending = None
        self.revision, self.tx_number, self.rx_number = 0, 0, 0
        self.draft = None
        self._cq_cache = None
        self._draft_cache_key = None
        self.playing = None
        self.live = self.microphone = self.list_inputs = None
        self.self_until = 0.
        self.lost_blocks = 0
        self.sink_lock = threading.Lock()
        self.contacts, self.edits, self.tx_scripts = [], [], []
        self.history = []
        #: The kind and text of the last over of ours that said something to the partner.
        self.last_over = None
        self.receiving = False
        #: What the modem says of the signal being received, if it has one.
        self.signal = None
        self._approved_at, self._quiet_since = None, 0.
        self.latest = None
        self.started = utc()
        self.contact_started = self.started
        self._closed = False
        selection = recording_selection or resolve_recording(config=cfg if hasattr(cfg, 'recording') else None)
        self.recording = RecordingSession(selection.policy, self.directory, source=selection.source,
            report=lambda text: self.events.put(dict(kind='notice', text=text)))
        self.boundaries = ContactBoundaries(self.recording, run=str(self.directory))
        self._record_epoch = time.monotonic()
        self._record_rx = self.recording.stream('raw-rx', rate=RATE, clock='input')
        self._record_tx = self.recording.stream('submitted-tx', rate=RATE, clock='output')
        self._record_tx.row['monotonic_origin'] = self._record_epoch
        self._participation_lock = threading.Lock()
        self._generation = 0
        self._candidate = self._candidate_key = None
        self._candidate_rx = self._candidate_tx = False
        self._contact_logged = False

    @property
    def reporter(self):
        return self.reporters.get(self.waveform.name)

    @reporter.setter
    def reporter(self, client):
        self.reporters[self.waveform.name] = client

    def _maps(self):
        return {id(client): client for client in self.reporters.values()}.values()

    def _report_mode(self, name):
        client = self.reporters[name]
        return dict(mode=self.mode(name).spotted) if isinstance(client, HamDV) else {}

    def mode(self, name):
        if not name or name == self.waveform.name:
            return self.waveform
        return self.waveform.modes[name]

    def reply_mode(self):
        if self.contact.partner:
            return self.heard_modes.get(self.contact.partner, self.send_mode)
        return self.last_heard_mode or self.send_mode

    def remember_mode(self, signal, call):
        name = signal.get('waveform', self.waveform.name)
        self.last_heard_mode = name
        if self.contact.partner and call in self.contact.partner:
            call = self.contact.partner
        if call:
            self.heard_modes[call] = name

    def _positions(self):
        return {'input': self._record_rx.position,
                'output': max(self._record_tx.position, round((time.monotonic() - self._record_epoch) * RATE))}

    def select_partner(self, call):
        if call == self.contact.partner and not self._contact_logged:
            self.contact.confirm(call)
            return
        if self.last_heard_mode and (not self.contact.heard or self.contact.heard.de in call):
            self.heard_modes[call] = self.last_heard_mode
        self.last_sent_mode = None
        self._end_candidate('partner replaced')
        self.contact.confirm(call)
        self.contact_started = utc()
        self._contact_logged = False
        if call and not (self.test or self.replay or self.monitor):
            self._generation += 1
            self._candidate_key = (str(self.directory), self.reply_mode(), 'voice',
                                   self.contact.own_call, 'partner', self._generation)
            self._candidate = self.boundaries.established(self._candidate_key, call,
                                                        self._positions(), provisional=True)

    def reset_partner(self):
        self._end_candidate('partner reset')
        self.last_over = None
        self.last_heard_mode = self.last_sent_mode = None
        self.contact.reset()

    def _end_candidate(self, reason, *, operator=False, wait=False):
        with self._participation_lock:
            candidate, self._candidate = self._candidate, None
            keep = bool(operator or self._candidate_rx and self._candidate_tx)
            self._candidate_rx = self._candidate_tx = False
        if candidate is None:
            return
        self.recording.enrich(candidate, keep=keep)
        decided = threading.Event() if wait else None
        self.boundaries.ended(self._candidate_key, self._positions(), reason,
                              keep=keep, decided=decided.set if decided else None)
        if decided is not None and not wait_until(decided.wait, time.monotonic() + 5):
            self.recording.report_later('Recording contact decision acknowledgement timed out')

    def event(self, kind, /, **record):
        data = {'utc': utc(), **record, 'kind': kind}
        with self.sink_lock:
            with (self.directory / 'events.jsonl').open('a', encoding='utf-8') as stream:
                stream.write(json.dumps(data) + '\n')
            mode = data.get('waveform')
            if (mode in DIGITAL and kind in ('heard', 'sent') or kind == 'mic_transcript'
                    or kind == 'sent' and data.get('source')) and not data.get('transcribing'):
                if kind == 'heard':
                    text = data['content_text']
                    signal = data['recognition']['signal']
                    identity = ' '.join(filter(None, [signal.get('text'), signal.get('grid')]))
                else:
                    text, identity = data['script'], self.contact.own_call
                state = 'interrupted' if data.get('cancelled') else 'sent' if kind == 'mic_transcript' else kind
                with (self.directory / 'transcript.txt').open('a', encoding='utf-8') as stream:
                    stream.write(f"{data['utc']} {state} {DIGITAL.get(mode, 'SSB')} {identity}  {text}\n")
        return data

    def start_models(self):
        if self.cfg.voice.language_backend == 'openai' and (self.watermark_name or self.tx_mark.mode != 'off'):
            raise ValueError('Transmission marks and watermarks require language_backend="local"')
        self.speech = self.waveform.open_modem(self.cfg.voice, self.directory)
        if self.waveform.notice:
            self.events.put(dict(kind='notice', text=self.waveform.notice))
        self.language = Language.from_settings(self.cfg.voice, self.directory)
        if self.watermark_name:
            from .watermark import Encoder, Options
            self.watermark_encoder = Encoder(self.language, Options(codebook=self.watermark_name, symbol_bits=1,
                method='logit'), key=self.watermark_key)
            self.event('watermark_configuration', codebook=self.watermark_name,
                       vocabulary=self.watermark_encoder.codebook.words,
                       vocabulary_sha256=self.watermark_encoder.codebook.digest)
        elif self.test and self.cfg.voice.language_backend == 'local':
            self.mark_codec = LLMMark(self.language, key=self.watermark_key)
            self.event('tx_mark_configuration', layer='llm-logit-bias',
                       vocabulary=self.mark_codec.words, vocabulary_sha256=self.mark_codec.digest,
                       keyed=self.mark_codec.keyed)
        # llama.cpp writes its own memory allocation detail; RSS plus MLX pool is
        # sampled by the speech host and the language process has a separate sample.
        import subprocess
        language_rss = 0
        if self.language.process is not None:
            # The host and the process that keeps it are a group of their own.
            rss = subprocess.run(['ps', '-o', 'rss=', '-g', str(self.language.process.pid)],
                                 capture_output=True, text=True, timeout=2)
            language_rss = sum(map(int, rss.stdout.split())) * 1024 / 1e9
        total = self.speech.ready['rss_gb'] + language_rss
        self.event('models_loaded', measured_rss_gb=total, memory_gb=self.cfg.models.memory_gb,
                   settings=asdict(self.cfg.voice))
        if total > self.cfg.models.memory_gb:
            self.events.put(dict(kind='notice', text=f'Model RSS {total:.1f} GB exceeds memory ceiling '
                                 f'{self.cfg.models.memory_gb:g} GB; continuing.'))

    def start_audio(self):
        import sounddevice as sd
        if self.replay:
            self.thread = threading.Thread(target=self._replay, daemon=True)
        else:
            if not self.audio_ready:
                self.prepare_audio()
            self.capture = sd.InputStream(device=pcm_device(self.input_device, 'in'),
                samplerate=RATE, channels=1, blocksize=BLOCK, dtype='float32', callback=self._capture,
                latency=CAPTURE_LATENCY_S)
            audio_copy.offer(self)
            host = host_api_name(self.capture)
            self._capture_stamps = not timestamp_limitation(host)
            if host == 'ALSA':
                self._record_rx.alsa_loss = rates.AlsaLoss(BLOCK, RATE)
            self.capture.start()
            self.thread = threading.Thread(target=self._receive, daemon=True)
        self.thread.start()

    def prepare_audio(self):
        """Validate concrete live endpoints before opening CAT or the RTS line."""
        import sounddevice as sd
        if not self.test and (self.input_device is None or self.input_device == ''):
            raise ValueError('Name the radio receive device before starting audio')
        self.input_device = pcm_device(self.input_device, 'in')
        sd.check_input_settings(device=self.input_device, channels=1, dtype='float32', samplerate=RATE)
        if not self.monitor and not self.replay:
            if not self.test and (self.output_device is None or self.output_device == ''):
                raise ValueError('Name the rig output device before starting audio')
            self.output_device = pcm_device(self.output_device, 'out')
            sd.check_output_settings(device=self.output_device, channels=1, dtype='float32', samplerate=RATE)
        if self.preview_device is not None:
            self.preview_device = self._playback_device(preview=True)
            sd.check_output_settings(device=self.preview_device, channels=1, dtype='float32', samplerate=RATE)
        self.audio_ready = True
        self.event('audio_ready', input_device=self.input_device, output_device=self.output_device,
                   preview_device=self.preview_device, sample_rate=RATE)

    def _playback_device(self, preview=False):
        import sounddevice as sd
        if not preview:
            if not self.test and (self.output_device is None or self.output_device == ''):
                raise ValueError('Name the rig output device before sending')
            return pcm_device(self.output_device, 'out')
        device = pcm_device(self.preview_device, 'out')
        if not self.test:
            # Resolve the default too: an OS default can be the rig codec.
            if device is None:
                device = int(sd.default.device[1])
            rig_device = pcm_device(self.output_device, 'out')
            if rig_device is None or device == rig_device:
                raise ValueError('Preview must use local speakers; set --preview-output to a device distinct from the rig codec')
        return device

    def _receive_failed(self, exc):
        if self.receive_failure:
            return
        self.receive_failure = str(exc)
        self.receiving = False
        self.events.put(dict(kind='receive_error', text=self.receive_failure))

    def check_receive(self):
        if self.capture is not None and not self.receive_failure:
            try:
                if not self.capture.active:
                    self._receive_failed(RuntimeError('Receive audio stream stopped; restart the session'))
            except Exception as exc:
                self._receive_failed(exc)

    def _capture(self, audio, frames, times, status):
        at = time.monotonic()
        if self._capture_stamps and times is not None:
            # A deep buffer can hand over blocks some time after they were heard.
            waited = times.currentTime - times.inputBufferAdcTime - frames / RATE
            at -= min(max(waited, 0.), 2 * CAPTURE_LATENCY_S)
        candidate = self._candidate
        missing = 0
        try:
            before = self._record_rx.position
            self._record_rx.push_adc(audio[:, 0], times if self._capture_stamps else None,
                                     overflow=bool(getattr(status, 'input_overflow', False)))
            if before:
                missing = self._record_rx.position - before - frames
        except Exception as exc:
            self.recording.report_later(f'Recording voice RX: {exc}')
        item = (audio[:, 0].copy(), self.playing is not None or at < self.self_until, at,
                candidate)
        audio_copy.captured(self, item[0], transmitting=item[1])
        if self.receiver is not None:
            self.receiver(item[0], item[1], candidate is not None)
        if self.speakers is not None and not item[1]:
            self.speakers.capture(item[0], at)
        if 0 < missing <= RATE:
            # Silence of the same length keeps the symbol clock through a short loss.
            item = np.concatenate((np.zeros(missing, np.float32), item[0])), *item[1:]
        elif missing > RATE:
            self.lost_blocks += 1
        try:
            self.blocks.put_nowait(item)
        except queue.Full:
            self.lost_blocks += 1

    def _ear(self):
        if self.waveform.pause_s is None:
            return SpeechEar(self)
        ear = self.waveform.ear(self.receive_max_over_s)
        if self.waveform.name in DIGITAL and self.speakers is not None and not self.replay:
            ear.play = self.speakers.decoded
        return ear

    def retune(self, hz, *, leave=False):
        """Move the dial. `leave` goes in the middle of a received over and keeps the words read so far."""
        if not self.tune_radio or not 1_000_000 <= hz <= 60_000_000:
            raise ValueError('Choose a dial between 1 and 60 MHz.')
        if not self._tuning.acquire(timeout=.5 if leave else 0):
            raise ValueError('Receiver busy. Choose again between overs.')
        try:
            if (self.playing or self.waiting or self.receiving and not leave or self.receive_failure
                    or self._final and not self._final.done()
                    or self.blocks.qsize() >= 4 or not self.events.empty()
                    or self.rig is not None and not self.rig.receiver_free):
                raise ValueError('Wait for the over to finish before tuning.')
            if self.filters:
                self.filters.restore(hz)
            self.cancel_draft()
            self.reset_partner()
            self.history.clear()
            self.edits.clear()
            self.latest = self.signal = self.speaker_mode = None
            live, self.running, self.receiving = self.running, None, False
            if live and live.turn.text:
                self.conversation.append(replace(live.turn))
            self.heard_modes.clear()
            self._reported = None
            self._cq_cache = None
            self.dial_hz = hz
            self._tuned_at = float('inf')
            try:
                if self.speakers is not None:
                    self.speakers.discard()
                self.tune_radio(hz)
            except Exception:
                self.dial_hz = None
                for client in self._maps():
                    client.tuned(0)
                raise
            finally:
                self._tuned_at = self._quiet_since = time.monotonic()
            for client in self._maps():
                client.tuned(hz)
            self.event('retuned', dial_hz=hz)
        finally:
            self._tuning.release()

    def _receive(self):
        ear = self._ear()
        lost = 0
        waiting = np.zeros(0, np.float32)
        tuned_at = 0.
        previous_own = None
        previous_candidate = None
        try:
            while not self.stop.is_set():
                try:
                    audio, own, at, candidate = self.blocks.get(timeout=.2)
                except queue.Empty:
                    continue
                with self._tuning:
                    if at < self._tuned_at:
                        continue
                    if tuned_at != self._tuned_at:
                        tuned_at, ear, previous_own = self._tuned_at, self._ear(), None
                        waiting = waiting[:0]
                    if self.lost_blocks != lost:
                        lost = self.lost_blocks
                        for previous in ear.finish():
                            self._decode(previous, candidate=previous_candidate)
                        self.running = self._reported = None
                        self.receiving = False
                        ear, waiting = self._ear(), waiting[:0]
                        self.speech.request('vad_reset')
                        self.events.put(dict(kind='notice', text='Receive audio was interrupted.'))
                    if previous_own is not None and (own != previous_own or candidate != previous_candidate):
                        # A quick answer after our audio is a new over, even before
                        # VAD has accumulated its normal end-of-over silence.
                        for previous in ear.finish():
                            self._decode(previous, candidate=previous_candidate)
                        ear, waiting = self._ear(), waiting[:0]
                        self.receiving = False
                    if own or self.playing:
                        self.running = None
                    previous_own = own
                    previous_candidate = candidate
                    waiting = np.concatenate((waiting, audio))
                    segments = []
                    while len(waiting) >= BLOCK:
                        block, waiting = waiting[:BLOCK], waiting[BLOCK:]
                        segments += ear.feed(block, own, at - len(waiting) / RATE)
                    self.receiving |= (ear.receiving or bool(self.reporter and segments)) and not own
                    self.signal = ear.signal
                    if self.signal and not own and not self.playing:
                        self._report(self.signal, at)
                    elif not segments:
                        self._reported = None
                if self.receiving:
                    self._quiet_since = at
                for segment in segments:
                    self._decode(segment, candidate=candidate)
                    self._quiet_since = segment.ended
                self.receiving = ear.receiving and not own
                if self.waveform.spoken and self.receiving:
                    self._progress(ear)
                else:
                    self.running = None
        except Exception as exc:
            self._receive_failed(exc)
        finally:
            self.running = None

    def _progress(self, ear):
        if self.playing or self.stop.is_set() or not ear.duration:
            self.running = None
            return
        mode = (self.signal or {}).get('waveform', self.waveform.name)
        live = self.running
        if live is None or live.turn.mode != mode:
            self.running = live = Running(mode)
        live.turn.signal = self.signal
        if self.signal:
            live.turn.call = self.waveform.callsign(self.signal)
        if ear.duration < live.check or self._reading and not self._reading.done():
            return
        live.check = ear.duration + 1.6
        if ear.duration < live.through + 9.8:
            live.check = min(live.check, live.through + 9.8)
        section = ear.section(min(12., max(3., ear.duration - live.through + 1.)))
        self._reading = self._reader.submit(live.read, section, self.speech, self.contact.own_call, self.contact.partner)
        def checked(future):
            if self.running is live and not future.cancelled() and (error := future.exception()):
                self.events.put(dict(kind='notice', text=f'Could not read this section: {error}'))
        self._reading.add_done_callback(checked)

    def _replay(self):
        try:
            audio, rate = read_wav(self.replay)
            audio = resample(audio, rate, RATE)
            ear = self._ear()
            for offset in range(0, len(audio), BLOCK):
                if self.stop.is_set():
                    return
                block = np.zeros(BLOCK, np.float32)
                kept = audio[offset:offset + BLOCK]
                block[:len(kept)] = kept
                for segment in ear.feed(block, False, offset / RATE):
                    self._decode(segment)
                self.receiving, self.signal = ear.receiving, ear.signal
                if self.waveform.spoken and self.receiving:
                    self._progress(ear)
                else:
                    self.running = None
            for segment in ear.finish():
                self._decode(segment)
            self.events.put(dict(kind='replay_done', text='Recording finished.'))
        except Exception as exc:
            self._receive_failed(exc)
        finally:
            self.receiving = False
            self.signal = self.running = None

    def _report(self, signal, at, *, final=False):
        mode = self.speaker_mode = signal.get('waveform', self.waveform.name)
        if self.replay or not self.dial_hz or self.playing:
            return
        call = self.waveform.callsign(signal)
        if call and self.spots:
            self.spots(self.mode(mode).spot(signal, self.dial_hz, time.time()))
        wave = self.mode(mode)
        if mode not in self.reporters or call == self.contact.own_call or not call and (not wave.hamdv or final):
            return
        if self._reported:
            previous, station, due = self._reported
            if (mode, call) == (previous, station) and (final or at < due):
                return
        self.reporters[mode].heard(call, signal['snr_db'], **self._report_mode(mode))
        self._reported = mode, call, at + wave.report_interval

    def _decode(self, segment, *, candidate=...):
        live, self.running = self.running, None
        turn = None
        if not segment.self_copy:
            if segment.signal:
                self._report(segment.signal, segment.ended, final=True)
                self._reported = None
            signal = segment.signal or {}
            mode = signal.get('waveform', self.waveform.name)
            turn = replace(live.turn) if live and live.turn.mode == mode else Turn(utc(), mode)
            turn.signal = segment.signal
            if not signal.get('tentative'):
                self.conversation.append(turn)
        if candidate is ...:
            candidate = self._candidate
        args = segment, turn, candidate, self.contact.partner
        if self.thread is None or self.replay or not self.waveform.spoken:
            self._transcribe(*args)
            return
        self._reading = self._final = self._reader.submit(self._transcribe, *args)
        self._final.add_done_callback(self._completed)

    def _completed(self, future):
        if not self.stop.is_set() and (error := future.exception()):
            self._receive_failed(error)

    def _transcribe(self, segment, turn, candidate, partner):
        call = self.waveform.callsign(segment.signal) if segment.signal is not None else ''
        mode = (segment.signal or {}).get('waveform', self.waveform.name)
        native = mode in DIGITAL and segment.spectrum is None
        if segment.spectrum is not None:
            sound = dict(spectrum=np.round(segment.spectrum, 2).tolist())
        else:
            audio = segment.audio if native else self.waveform.receive_chain().block(segment.audio)
            sound = dict(audio=audio.tolist(), rate=16000)
        result = self.speech.request('transcribe', **sound, own_call=self.contact.own_call, partner=partner)
        if self.waveform.spoken:
            result = _trusted(result)
        if segment.signal is not None:
            if segment.signal.get('tentative'):
                if not result['text'].strip():
                    return
                if turn:
                    self.conversation.append(turn)
            result['signal'] = segment.signal
        self.rx_number += 1
        stem = f'over-{self.rx_number:03d}'
        content, received_mark, mark_evidence = result['text'], None, None
        carrier = None
        if self.mark_codec is not None:
            carrier, candidate_body = self.mark_codec.split(result['text'], self.waveform.name)
            if carrier:
                sender_calls = self.waveform.callsigns(candidate_body)
                sender = ','.join(call for call in sorted(sender_calls)
                                  if call != self.contact.own_call) or partner or 'unknown'
                stream = 'self' if segment.self_copy else 'partner:' + sender
                mark_evidence = self.mark_codec.observe(carrier, stream=stream)
                received_mark = mark_evidence['mark']
                # A discourse marker alone is not proof of a carrier. Keep
                # ordinary unmarked conversation intact while evidence is weak.
                if received_mark:
                    content = candidate_body
        candidates = self.waveform.callsigns(content)
        if call:
            candidates.append(call)
        raw, over = {}, None
        if (result['text'] or segment.signal is not None and candidates) and not segment.self_copy:
            raw, over = self.waveform.parse(self.language, dict(result, text=content), candidates, self.contact.own_call)
        watermark = None
        if self.watermark_encoder is not None:
            # The experimental prefix ends at the spoken discourse marker.
            prefix = re.split(r'\banyway\b', result['text'], maxsplit=1, flags=re.I)[0]
            watermark = self.watermark_encoder.codebook.score(prefix)
            watermark['signature_match'] = watermark['symbol'] == 0
        with self._participation_lock:
            if (candidate is not None and candidate == self._candidate and not segment.self_copy
                    and over is not None and over.de == partner and partner in candidates
                    and (not over.to or over.to == self.contact.own_call)):
                self._candidate_rx = True
        data = self.event('self' if segment.self_copy else 'heard',
            waveform=mode, started=segment.started, ended=segment.ended, speech_probability=segment.speech_probability,
            recognition=result, content_text=content, transmission_mark=received_mark,
            mark_evidence=mark_evidence,
            calls=candidates, extracted=raw, over=over.record() if over else None,
            partner_hint=partner, watermark=watermark, running_sections=turn.sections if turn else 0)
        if turn:
            turn.mode, turn.signal, turn.text = mode, segment.signal, content
            turn.call = call or (over.de if over else '')
        if segment.self_copy:
            data['loopback_calls_ok'] = self.contact.own_call in candidates
        (self.directory / f'{stem}.json').write_text(json.dumps(data, indent=2) + '\n', encoding='utf-8')
        data.update(audio=segment.audio, rate=16000 if native else RATE)
        if segment.spectrum is not None and not segment.self_copy:
            data['spectrum'] = segment.spectrum
        self.events.put(data)

    def change_mode(self):
        """Send a ready draft in the next mode, or choose the mode of the overs to come."""
        if self.pending or self.playing is not None:
            raise ValueError('Wait for the draft before changing mode.')
        names = list(self.waveform.modes or [self.waveform.name])
        if len(names) == 1:
            raise ValueError(f'Only {DIGITAL[names[0]]} is available.')
        name = names[(names.index(self.draft_mode if self.draft else self.send_mode) + 1) % len(names)]
        draft = self.draft
        if not draft or draft['kind'] == 'cq':
            self.send_mode, self.last_heard_mode = name, None
        if not draft:
            return name
        self.cancel_draft()
        self.draft_mode = name
        self.pending = self.executor.submit(self._synthesize, self.mode(name), dict(draft, revision=self.revision))
        return name

    def make_draft(self, kind, text, *, mode=None):
        if self.playing is not None:
            raise ValueError('Finish or cancel the playing over before changing the draft.')
        self.revision += 1
        revision = self.revision
        self.draft = None
        # Plain CQs are immutable audio for these settings. Marked experiments
        # still generate new cover when explicitly drafting a new CQ.
        self.draft_mode = mode or (self.send_mode if kind == 'cq' else self.reply_mode())
        wave = self.mode(self.draft_mode)
        key = (text, self.cfg.voice, wave) if kind == 'cq' and self.tx_mark.mode == 'off' and not self.watermark_name else None
        self._draft_cache_key = key
        if key is not None and self._cq_cache is not None and self._cq_cache[0] == key:
            cached = self._cq_cache[1]
            self.pending = Future()
            self.pending.set_result(dict(cached, revision=revision, cache_hit=True, synthesis_s=0.,
                cached_from_revision=cached.get('cached_from_revision', cached['revision'])))
        else:
            self.pending = self.executor.submit(self._render_over, kind, text, revision,
                                                candidate=self._candidate, wave=wave)
        return revision

    def set_tx_mark(self, tag):
        if tag.mode != 'off' and self.cfg.voice.language_backend == 'openai':
            raise ValueError('Transmission marks require language_backend="local"')
        if not self.test or self.rig is not None or self.monitor or self.replay:
            raise ValueError('Transmission marks are currently available in computer tests only')
        if self.playing is not None:
            raise ValueError('Finish or cancel playback before changing the mark')
        if self.watermark_name:
            raise ValueError('Restart without legacy --watermark to use the integrated mark control')
        self.cancel_draft()
        self.tx_mark = tag
        if self.mark_codec is not None:
            self.mark_codec.reset('self')
        self.event('tx_mark_changed', mark=tag.record())

    @property
    def voice_key_limit_s(self):
        from hfmodem.core.rigs import RIGS, clamp_key_limit
        return clamp_key_limit(self.cfg.rig.voice_max_key_s,
            profile=RIGS.get(self.cfg.selected_rig, {}), name=self.cfg.selected_rig,
            setting="[rig] voice_max_key_s")

    def _render_over(self, kind, text, revision, decision=None, *, candidate=None, wave):
        source_text = self.codec.identify(text, self.contact.own_call)
        if self.waveform.spoken:
            source_text = self.codec.vary_calls(source_text,
                (self.contact.own_call, self.contact.partner), self.cfg.voice.phonetics, seed=revision)
        spoken = source_text
        tag = self.tx_mark
        mark_generation = None
        if tag.mode != 'off':
            if not self.test or self.rig is not None:
                raise ValueError('Marked transmission experiment cannot use a rig')
            if self.mark_codec is None:
                raise ValueError('Start the language model before generating a marked transmission')
            _, spoken = self.mark_codec.split(spoken, self.waveform.name)
            source_text = spoken
            from .cover import TOPICS
            # Vary neutral cover topics so repeated overs do not merely repeat
            # the same small vocabulary. Neither topic nor prompt carries data.
            topic = tuple(TOPICS)[(revision - 1) % len(TOPICS)]
            mark_generation = self.mark_codec.generate(tag, topic=topic, seed=revision)
            carrier = mark_generation['text']
            spoken = (carrier + ' Anyway, ' + spoken if self.waveform.spoken
                      else self.codec.body(carrier) + ' BT ' + spoken)
        spoken, watermark = self.mark_text(spoken, seed=revision) if kind in ('exchange', 'free') else (spoken, None)
        return self._synthesize(wave, dict(kind=kind, text=spoken, source_text=source_text,
            tx_mark=tag.record(), watermark=watermark, mark_generation=mark_generation,
            revision=revision, candidate=candidate, conversation_decision=decision))

    def _synthesize(self, wave, draft):
        timing = self.speech.request('synthesize', text=draft['text'])
        audio, rate = np.asarray(timing['audio'], np.float32), timing['rate']
        options = {}
        if wave.name == 'voice':
            options['compression'] = self.cfg.voice.compression
        elif wave.name in DIGITAL:
            options.update(callsign=self.contact.own_call, grid=self.cfg.station.grid)
        speech = None if wave.name == 'cw' else resample(audio, rate, 16000)
        drive = self.cfg.voice.drive
        audio = wave.condition(audio, rate, levels.TX_DRIVE if drive is None else drive, **options)
        duration = len(audio) / RATE
        ceiling = self.voice_key_limit_s - self.cfg.rig.ptt.settle_s
        if self.test and wave.name == 'cw' and draft['tx_mark']['mode'] != 'off':
            # Wording carries the mark, so computer-only CW can take longer.
            # The radio render ceiling and keyer timing are unchanged.
            ceiling = 180.
        if duration > ceiling:
            raise ValueError(f'Over is {duration:.1f}s; shorten it below {ceiling:.1f}s for the key watchdog.')
        return dict(draft, waveform=wave.name, duration_s=duration, audio=audio, speech=speech, rate=RATE,
                    synthesis_s=timing.get('elapsed_s'))

    def mark_text(self, text, seed=1):
        if self.watermark_encoder is None:
            return text, None
        if not self.test or self.rig is not None or self.waveform.name != 'voice':
            raise ValueError('Watermark experiment cannot run on a rig or CW session')
        from .cover import topic_from
        context = ' '.join(entry['text'] for entry in self.history[-2:])
        generated = self.watermark_encoder.generate(0, topic=topic_from(context), seed=seed)
        # Preserve every factual word and the final trusted ID verbatim.
        spoken = generated['text'] + ' Anyway, ' + text
        return spoken, dict(original_text=text, carrier=generated, signature=self.watermark_name)

    def make_free(self, text, conversation=False, may_close=False):
        if self.playing is not None:
            raise ValueError('Finish or cancel the playing over first.')
        self.revision += 1
        revision = self.revision
        self.draft = None
        self._draft_cache_key = None
        history = [dict(entry, text=self.codec.dialogue_text(entry['text'], self.contact.own_call,
                                                        self.contact.partner))
                   for entry in self.history]
        candidate = self._candidate
        self.draft_mode = self.reply_mode()
        wave = self.mode(self.draft_mode)
        def render():
            kind, decision, reply, raw_reply = 'free', None, '', ''
            try:
                if conversation:
                    mode_args = {'mode': 'cw'} if self.waveform.name == 'cw' else {}
                    decision = self.language.converse(text, self.facts, history, may_close=may_close, **mode_args)
                    self.event('conversation_model', result=decision)
                    reply = decision['reply']
                    if decision['action'] == 'close':
                        kind = 'close'
                        reply = self.codec.close(self.contact.own_call, self.contact.partner)
                else:
                    reply = self.language.draft(text, self.facts, **({'mode': 'cw'} if self.waveform.name == 'cw' else {}))
                raw_reply = reply
                self.event('reply_model', reply=reply, revision=revision, over_kind=kind)
                if kind != 'close':
                    scan = reply
                    # A spelled Maidenhead grid can contain a substring that
                    # resembles a call. It is already a trusted station fact.
                    grid = self.facts.get('grid')
                    if grid:
                        for form in (grid, self.codec.spell_grid(grid)):
                            pattern = re.escape(form).replace(r'\ ', r'[\s,]+')
                            scan = re.sub(r'\b' + pattern + r'\b', '', scan, flags=re.I)
                    found = self.waveform.callsigns(scan)
                    unknown = [call for call in found if call not in (self.contact.own_call, self.contact.partner)]
                    if unknown:
                        raise ValueError('Model used an unconfirmed callsign: ' + ', '.join(dict.fromkeys(unknown)))
                    if found:
                        # The codec owns station identity. Known identifiers in
                        # a tiny model's response need not dead-end the contact.
                        reply = self.codec.dialogue_text(reply, self.contact.own_call, self.contact.partner)
                        if self.waveform.spoken:
                            reply = re.sub(r'\b(?:over|QRZ|73)[.!?\s]*$', '', reply, flags=re.I).strip(' ,;')
                        if not reply.strip(' .,!?:;'):
                            raise ValueError('Model returned only callsigns, with no conversational reply')
                if self.facts.get('grid'):
                    reply = re.sub(r'\b' + re.escape(self.facts['grid']) + r'\b',
                        self.codec.spell_grid(self.facts['grid']), reply, flags=re.I)
                return self._render_over(kind, reply, revision, decision, candidate=candidate, wave=wave)
            except (ValueError, RuntimeError, OSError) as exc:
                # Keep the candidate as text, never as playable audio. Enter
                # cannot transmit it until an operator accepts an edit.
                return dict(kind=kind, text=getattr(exc, 'reply', raw_reply or reply), revision=revision,
                            review_error=str(exc), conversation_decision=decision)
        self.pending = self.executor.submit(render)

    def poll_draft(self):
        if self.pending is None or not self.pending.done():
            return None
        pending, self.pending = self.pending, None
        result = pending.result()
        if result['revision'] != self.revision:
            return None
        if result.get('review_error'):
            self.draft = None
            self.event('draft_review', draft=result)
            return result
        self.draft = result
        if result['kind'] == 'cq' and self._draft_cache_key is not None:
            self._cq_cache = (self._draft_cache_key, dict(result))
        self.event('draft', draft={k: v for k, v in result.items() if k not in ('audio', 'speech')})
        return result

    def cancel_draft(self):
        self.revision += 1
        if self.pending:
            self.pending.cancel()
            self.pending = None
        self.draft = self._approved_at = None
        self._draft_cache_key = None

    def send(self):
        """Key the approved draft: at once, or after the other station's over where the waveform shows one."""
        if self.waveform.pause_s is None or self.draft is None or self.playing is not None:
            self.play()
        else:
            self._approved_at = time.monotonic()
            self.take_turn()

    @property
    def waiting(self):
        """Whether an approved over waits for the frequency."""
        return self._approved_at is not None

    def clear_to_send(self, now):
        return (not self.receiving and self.blocks.qsize() < 4
                and now >= self._quiet_since + (self.waveform.pause_s or 0.))

    def begin_live(self, keyboard=None):
        from .livetalk import LiveOver
        if self.monitor or self.replay or not self.waveform.spoken or self.playing or self.live:
            raise ValueError('Live speech needs an idle voice session.')
        if keyboard is None and self.microphone is None:
            if self.list_inputs is None:
                raise ValueError('Use voice fly --mic or --mic NAME to talk.')
            def list_devices():
                try:
                    next(self.list_inputs(self.stop), None)
                except (OSError, RuntimeError) as exc:
                    self.events.put(dict(kind='notice', text=str(exc)))
            threading.Thread(target=list_devices, name='voice-inputs', daemon=True).start()
            return
        self.cancel_draft()
        self.live = LiveOver(self, keyboard)

    def poll_live(self):
        try:
            self.live.poll()
        except BaseException:
            self.finish_playback(cancelled=True)
            raise

    def take_turn(self):
        """Key an approved over once the other station's is done and all that was received is read."""
        now = time.monotonic()
        if self.clear_to_send(now):
            self._approved_at = None
            self.play()
        elif now > self._approved_at + self.APPROVAL_S:
            self._approved_at = None
            self.events.put(dict(kind='notice', text='The other station is still sending. Enter sends your over once it stops.'))

    def play(self, preview=False, *, live=None):
        """Main-thread Enter/preview, or the computer-only simulation pilot.

        Computer mode never instantiates Rig. Radio mode opens output before key,
        uses Rig.key's emission check/watchdog, and releases PTT before stream teardown.
        """
        import sounddevice as sd
        if self.playing is not None or (self.draft is None and live is None):
            return
        if (self.monitor or self.replay) and not preview:
            raise ValueError('Monitor/replay sessions cannot transmit or play drafts.')
        if not preview:
            if self.tune_radio and self.dial_hz is None:
                raise ValueError('Tune to a verified dial before sending.')
            self.check_receive()
            if self.receive_failure:
                raise ValueError('Receive failed; restart before sending: ' + self.receive_failure)
            if not self.test and self.rig is None:
                raise ValueError('Radio playback requires an armed rig')
        device = self._playback_device(preview)
        if self.rig is not None and not preview and self.radio_check is not None:
            self.event('prekey_readback', readback=self.radio_check())
        draft = self.draft if not live else dict(kind='free', text='', candidate=self._candidate,
                                                  waveform=self.reply_mode())
        self.output_done.clear()
        playing = dict(draft=draft, preview=preview, started=utc(), token=None, cancelled=False,
                       audio_complete=False, underruns=0)
        self.running = None
        self.playing = playing
        if self.speakers is not None:
            self.speakers.discard()
        audio = draft.get('audio')
        if not live and self.rig is not None and not preview:
            cap = self.voice_key_limit_s
            frames = max(0, int((cap - self.cfg.rig.ptt.settle_s - PLAYBACK_LATENCY_S) * RATE))
            if len(audio) > frames:
                audio = audio[:frames]
                playing['truncation'] = f"attended voice key reached its {cap:g} s limit; transmission truncated"
        tx_start = None
        def submitted(first, block):
            nonlocal tx_start
            if tx_start is None:
                tx_start = self._positions()['output']
            try:
                self._record_tx.push(tx_start + first, block)
            except Exception as exc:
                self.recording.report_later(f'Recording voice TX: {exc}')
            with self._participation_lock:
                if (draft.get('candidate') is not None and draft['candidate'] == self._candidate
                        and draft['kind'] not in ('cq', 'replay') and len(block)):
                    self._candidate_tx = True
        if live:
            callback = live.callback(playing, submitted)
        else:
            callback = playback_callback(audio, submitted=submitted if not preview else None,
                complete=lambda: playing.update(audio_complete=True),
                failed=lambda status: playing.update(audio_status=status),
                underrun=lambda: playing.update(underruns=playing['underruns'] + 1),
                tail=round(PLAYBACK_LATENCY_S * RATE), transmit=not preview)
        def finished():
            if self.playing is playing:
                self.output_done.set()
        try:
            quiet.check()
            self.output = sd.OutputStream(device=device, samplerate=RATE,
                channels=1, blocksize=BLOCK, dtype='float32', latency=PLAYBACK_LATENCY_S,
                callback=callback, finished_callback=finished)
            if live:
                if not self.clear_to_send(time.monotonic()) or self.receive_failure:
                    raise ValueError('Receive changed. Start again after the over.')
                live.deadline = time.monotonic() + self.voice_key_limit_s
            if self.rig is not None and not preview:
                # Sideband geometry matters: LSB audio occupies BELOW the dial.
                wave = self.mode(draft.get('waveform'))
                lo, hi = wave.emission_edges(self.dial_hz)
                token = self.rig.key(Emission(self.dial_hz, lo, hi, power_w=self.tx_power_w,
                    designator=wave.designator, technique=wave.name), why='operator-approved voice over',
                    settle_s=self.cfg.rig.ptt.settle_s, attended=True,
                    **(dict(open=True, key_limit_s=self.voice_key_limit_s) if live else dict(duration_s=len(audio) / RATE + PLAYBACK_LATENCY_S)))
                self.playing['token'] = token
                if wave.name in self.reporters:
                    self.reporters[wave.name].transmit(True, **self._report_mode(wave.name))
                time.sleep(self.cfg.rig.ptt.settle_s)
            if live:
                live.start()
            self.output.start()
            if self.speakers is not None and not preview and not live and draft.get('speech') is not None:
                self.speakers.decoded(draft['speech'])
                self.speakers.decoded(None)
        except BaseException:
            self.finish_playback(cancelled=True)
            raise

    def finish_playback(self, cancelled=False):
        playing = self.playing
        live, self.live = self.live, None
        if live:
            live.cancel()
        if playing is None:
            return None
        cancelled = (cancelled or not playing.get('audio_complete', True)
                     or bool(playing.get('audio_status')) or bool(playing.get('truncation')))
        # The line goes down before any PortAudio stop, file or model request.
        failures = []
        mode = playing['draft'].get('waveform', self.waveform.name)
        if self.rig is not None and not playing['preview']:
            try:
                self.rig.unkey(playing['token'])
                if playing['token'] is not None:
                    if mode in self.reporters:
                        self.reporters[mode].transmit(False, **self._report_mode(mode))
                    for client in self._maps():
                        if isinstance(client, HamDV) and client is not self.reporters.get(mode):
                            client.quiet_until = time.monotonic() + 2
            except BaseException as exc:
                failures.append(exc)
                cancelled = True
        self.self_until = time.monotonic() + (.12 if self.test else .5)
        output, self.output = self.output, None
        self.playing = None
        if output is not None:
            try:
                output.abort() if cancelled else output.stop()
            except BaseException as exc:
                failures.append(exc)
                cancelled = True
            finally:
                try:
                    output.close()
                except BaseException as exc:
                    failures.append(exc)
                    cancelled = True
        playing['cancelled'] = cancelled
        if cancelled and self.speakers is not None:
            self.speakers.discard()
        draft = playing['draft']
        transcribing = (live and not live.keyboard and live.recorded and self.speech and not self._closed
                        and getattr(self.speech, 'recognition', True) is not None)
        extra = {}
        if live:
            extra = dict(source='keyboard' if live.keyboard else 'microphone', encoder_gaps=live.gaps)
            if transcribing:
                extra['transcribing'] = True
            if not live.keyboard:
                extra['mic_peak_db'] = round(20 * np.log10(max(live.loudest, 1e-6)), 1)
            draft['text'] = ' '.join(live.keyboard.sent.split()) if live.keyboard else '(microphone)'
            playing['notice'] = live.error or live.notice or (f'Encoder gaps: {live.gaps}' if live.gaps else '')
        self.event('preview' if playing['preview'] else 'sent',
            waveform=mode, started_utc=playing['started'], ended_utc=utc(), cancelled=cancelled,
            audio_status=playing.get('audio_status', ''), underruns=playing.get('underruns', 0), truncation=playing.get('truncation', ''), script=draft['text'],
            cleanup_errors=[str(exc) for exc in failures],
            transmission_mark=draft.get('tx_mark'),
            test=self.test, key_token=asdict(playing['token']) if playing['token'] else None, **extra)
        if not playing['preview']:
            self.conversation.append(Turn(playing['started'], mode, self.contact.own_call, text=draft['text'],
                                          sent=True, cancelled=cancelled))
        if not cancelled and not playing['preview'] and not playing.get('audio_status'):
            self.contact.sent(draft['kind'])
            if draft['kind'] != 'cq':
                self.last_sent_mode = mode
            self.tx_scripts.append(draft['text'])
            if draft['kind'] not in ('cq', 'fill') and (not live or live.keyboard):
                self.last_over = draft['kind'], draft.get('source_text', draft['text'])
            if draft['kind'] != 'cq':
                self.history.append(dict(role='station', text=self.codec.dialogue_text(
                    draft.get('source_text', draft['text']), self.contact.own_call, self.contact.partner)))
            if draft['kind'] == 'close':
                self.log_contact(operator=False)
            # Keep the exact approved CQ ready for another Enter while listening.
            # A heard partner over or edit cancels it in the usual way. The
            # automatic computer pilot owns its own repeat scheduling.
            self.draft = draft if draft['kind'] == 'cq' and self.simulation is None else None
        if transcribing:
            history = self.history[-1] if not cancelled else None
            index = len(self.tx_scripts) - 1
            self._reader.submit(self._read_mic, live.recorded, self.conversation[-1], history, index, self.contact.partner)
        if failures:
            for extra in failures[1:]:
                failures[0].add_note(str(extra))
            raise failures[0]
        return playing

    def _read_mic(self, blocks, turn, history, index, partner):
        try:
            result = self.speech.request('transcribe', audio=np.concatenate(blocks).tolist(), rate=16000,
                                         own_call=turn.call, partner=partner)
            text = _trusted(result)['text'].strip()
            if text:
                turn.text = text
                if history is not None:
                    history['text'] = self.codec.dialogue_text(text, turn.call, partner)
                    self.tx_scripts[index] = text
        except Exception as exc:
            self.events.put(dict(kind='notice', text=f'Could not transcribe microphone: {exc}'))
        self.event('mic_transcript', waveform=turn.mode, started_utc=turn.utc,
                   cancelled=turn.cancelled, script=turn.text)

    def replay_heard(self):
        if not self.latest or self.playing is not None:
            return
        if self.speakers is not None:
            if 'spectrum' in self.latest:
                self.speakers.replay(self.latest['spectrum'])
                return
            if self.latest.get('waveform') in DIGITAL:
                self.speakers.replay(self.latest['audio'])
                return
        audio, rate = np.asarray(self.latest['audio'], np.float32), self.latest['rate']
        # Preview through the local speakers; it never uses the rig codec by default.
        previous = self.draft
        rec = self.latest.get('recording') or {}
        ref = next(iter(rec.get('lanes', {}).values()), {})
        origin = ref.get('actual', [0])[0]
        lo, hi = ref.get('selection', ref.get('actual', [0, len(audio)]))
        spans = [(lo, hi)]
        for a, b in ref.get('gaps', []):
            spans = [(c, d) for x, y in spans for c, d in ((x, min(y, a)), (max(x, b), y)) if c < d]
        try:
            for lo, hi in spans:
                part = audio[max(0, lo-origin):max(0, hi-origin)]
                self.draft = dict(kind='replay', text='replay heard over',
                    audio=resample(part, rate, RATE), duration_s=len(part)/rate,
                    source_start_sample=lo)
                self.play(preview=True)
                if self.playing is not None:
                    complete = wait_until(self.output_done.wait,
                                          time.monotonic() + self.draft['duration_s'] + 5)
                    self.finish_playback(cancelled=not complete)
                    if not complete:
                        break
        finally:
            self.draft = previous

    def log_contact(self, *, operator=True):
        if self._contact_logged:
            return
        self._end_candidate('disconnect', operator=operator, wait=True)
        heard = self.contact.copied
        wave = self.mode(self.last_sent_mode or self.reply_mode())
        record = dict(call=self.contact.partner, report_sent=self.contact.report_sent,
            report_received=heard.report if heard else '', name=heard.name if heard else '',
            qth=heard.qth if heard else '', started_utc=self.contact_started, ended_utc=utc(),
            frequency_hz=self.dial_hz, **wave.logged(self.dial_hz),
            test=self.test, edits=self.edits.copy())
        with (self.directory / 'contacts.jsonl').open('a', encoding='utf-8') as stream:
            stream.write(json.dumps(record) + '\n')
        self.contacts.append(record)
        self._contact_logged = True
        if wave.name in DIGITAL and self.dial_hz and not (self.test or self.replay or self.monitor):
            from hfmodem.station.qsolog import QsoLog
            log = QsoLog(self.directory / 'contacts.adi', self.contact.own_call, grid=self.cfg.station.grid)
            log.start(record['call'], at=datetime.fromisoformat(self.contact_started))
            log.commit(freq_hz=self.dial_hz, rst_sent=record['report_sent'], rst_rcvd=record['report_received'],
                       **wave.logged(self.dial_hz))

    def close(self):
        if self._closed:
            return
        self._closed = True
        self.stop.set()
        self.running = None
        failures = []
        def clean(action):
            try:
                action()
                return True
            except BaseException as exc:
                failures.append(exc)
                return False
        clean(lambda: self.finish_playback(cancelled=True))
        if self.filters:
            clean(self.filters.restore)
        if self.speakers is not None:
            clean(self.speakers.close)
        for client in self._maps():
            clean(client.close)
        if self.rig is not None:
            if clean(self.rig.close):
                self.rig = None
            else:
                clean(lambda: self.rig.panic_unkey('voice rig close failed'))
        if self.capture is not None:
            clean(self.capture.abort)
            clean(self.capture.close)
            audio_copy.withdraw(self)
        clean(self.cancel_draft)
        clean(lambda: self._reader.shutdown(wait=False, cancel_futures=True))
        clean(lambda: self.executor.shutdown(wait=False, cancel_futures=True))
        if self.speech is not None:
            clean(self.speech.close)
        if self.language is not None:
            clean(self.language.close)
        if self.thread is not None:
            clean(lambda: self.thread.join(timeout=2))
        clean(lambda: self._end_candidate('owner closed'))
        clean(lambda: self.boundaries.close_owner(self._positions(), 'owner closed'))
        clean(self.recording.close)
        if failures:
            for extra in failures[1:]:
                failures[0].add_note(str(extra))
            raise failures[0]


def model_hashes(settings, waveform='voice'):
    files = [Path(settings.language_model).expanduser()] if settings.language_backend == 'local' else []
    for directory in ((settings.recognition_model, settings.synthesis_model) if waveform != 'cw' else ()):
        if directory:
            files.extend(p for p in Path(directory).expanduser().rglob('*') if p.is_file())
    if waveform in DIGITAL:
        files.extend(net_paths(settings, waveform).values())
    result = {}
    for path in files:
        if path.is_file():
            with path.open('rb') as stream:
                result[str(path)] = hashlib.file_digest(stream, 'sha256').hexdigest()
    return result
