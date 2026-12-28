# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

"""The same supervised loop on computer audio, recordings, and an RTS-keyed rig."""
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import asdict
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
from hfmodem.core.recording import ContactBoundaries, RecordingSession, resolve_recording
from hfhost.waits import wait_until
from .audio import BLOCK, RATE, Segmenter, resample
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


class SpeechEar:
    """Overs by the sound of speech, and of silence after it."""

    signal = None

    def __init__(self, session):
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
        if waveform == 'freedv':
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
        self.contact = Contact(cfg.station.mycall.upper())
        self.facts = facts_from(cfg)
        self.events, self.blocks = queue.Queue(), queue.Queue(maxsize=1800)
        self.stop, self.output_done = threading.Event(), threading.Event()
        self.receiver = None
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

    def _positions(self):
        return {'input': self._record_rx.position,
                'output': max(self._record_tx.position, round((time.monotonic() - self._record_epoch) * RATE))}

    def select_partner(self, call):
        if call == self.contact.partner and not self._contact_logged:
            self.contact.confirm(call)
            return
        self._end_candidate('partner replaced')
        self.contact.confirm(call)
        self.contact_started = utc()
        self._contact_logged = False
        if call and not (self.test or self.replay or self.monitor):
            self._generation += 1
            self._candidate_key = (str(self.directory), self.waveform.name, 'voice',
                                   self.contact.own_call, 'partner', self._generation)
            self._candidate = self.boundaries.established(self._candidate_key, call,
                                                        self._positions(), provisional=True)

    def reset_partner(self):
        self._end_candidate('partner reset')
        self.last_over = None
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
                samplerate=RATE, channels=1, blocksize=BLOCK, dtype='float32', callback=self._capture)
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
        if status:
            self.lost_blocks += 1
        at = time.monotonic()
        candidate = self._candidate
        try:
            self._record_rx.push_adc(audio[:, 0], times if self._capture_stamps else None,
                                     overflow=bool(getattr(status, 'input_overflow', False)))
        except Exception as exc:
            self.recording.report_later(f'Recording voice RX: {exc}')
        item = (audio[:, 0].copy(), self.playing is not None or at < self.self_until, at,
                candidate)
        audio_copy.captured(self, item[0], transmitting=item[1])
        if self.receiver is not None:
            self.receiver(item[0], item[1], candidate is not None)
        try:
            self.blocks.put_nowait(item)
        except queue.Full:
            self.lost_blocks += 1

    def _ear(self):
        if self.waveform.pause_s is None:
            return SpeechEar(self)
        return self.waveform.ear(self.receive_max_over_s)

    def _receive(self):
        ear = self._ear()
        lost = 0
        previous_own = None
        previous_candidate = None
        try:
            while not self.stop.is_set():
                try:
                    audio, own, at, candidate = self.blocks.get(timeout=.2)
                except queue.Empty:
                    continue
                if self.lost_blocks != lost:
                    lost = self.lost_blocks
                    ear = self._ear()
                    self.speech.request('vad_reset')
                    self.events.put(dict(kind='notice', text=f'Audio gap ({lost} blocks lost); over discarded.'))
                if previous_own is not None and (own != previous_own or candidate != previous_candidate):
                    # A quick answer after our audio is a new over, even before
                    # VAD has accumulated its normal end-of-over silence.
                    for previous in ear.finish():
                        self._decode(previous, candidate=previous_candidate)
                    ear = self._ear()
                    self.receiving = False
                previous_own = own
                previous_candidate = candidate
                segments = ear.feed(audio, own, at)
                self.receiving |= ear.receiving and not own
                self.signal = ear.signal
                if self.receiving:
                    self._quiet_since = at
                for segment in segments:
                    self._decode(segment, candidate=candidate)
                    self._quiet_since = segment.ended
                self.receiving = ear.receiving and not own
        except Exception as exc:
            self._receive_failed(exc)

    def _replay(self):
        try:
            audio, rate = read_wav(self.replay)
            audio = resample(audio, rate, RATE)
            ear = self._ear()
            for offset in range(0, len(audio), BLOCK):
                if self.stop.is_set():
                    break
                block = np.zeros(BLOCK, np.float32)
                kept = audio[offset:offset + BLOCK]
                block[:len(kept)] = kept
                for segment in ear.feed(block, False, offset / RATE):
                    self._decode(segment)
            for segment in ear.finish():
                self._decode(segment)
            self.events.put(dict(kind='replay_done', text='Recording finished.'))
        except Exception as exc:
            self._receive_failed(exc)

    def _decode(self, segment, *, candidate=...):
        self.rx_number += 1
        stem = f'over-{self.rx_number:03d}'
        partner = self.contact.partner
        if candidate is ...:
            candidate = self._candidate
        if segment.spectrum is None:
            sound = dict(audio=self.waveform.receive_chain().block(segment.audio).tolist(), rate=16000)
        else:
            sound = dict(spectrum=np.round(segment.spectrum, 2).tolist())
        result = self.speech.request('transcribe', **sound, own_call=self.contact.own_call, partner=partner)
        if segment.signal is not None:
            result['signal'] = segment.signal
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
        if segment.signal is not None and (call := self.waveform.callsign(segment.signal)):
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
            started=segment.started, ended=segment.ended, speech_probability=segment.speech_probability,
            recognition=result, content_text=content, transmission_mark=received_mark,
            mark_evidence=mark_evidence,
            calls=candidates, extracted=raw, over=over.record() if over else None,
            partner_hint=partner, watermark=watermark)
        if segment.self_copy:
            data['loopback_calls_ok'] = self.contact.own_call in candidates
        (self.directory / f'{stem}.json').write_text(json.dumps(data, indent=2) + '\n', encoding='utf-8')
        data.update(audio=segment.audio, rate=RATE)
        self.events.put(data)

    def make_draft(self, kind, text):
        if self.playing is not None:
            raise ValueError('Finish or cancel the playing over before changing the draft.')
        self.revision += 1
        revision = self.revision
        self.draft = None
        # Plain CQs are immutable audio for these settings. Marked experiments
        # still generate new cover when explicitly drafting a new CQ.
        key = (text, self.cfg.voice, self.waveform) if kind == 'cq' and self.tx_mark.mode == 'off' and not self.watermark_name else None
        self._draft_cache_key = key
        if key is not None and self._cq_cache is not None and self._cq_cache[0] == key:
            cached = self._cq_cache[1]
            self.pending = Future()
            self.pending.set_result(dict(cached, revision=revision, cache_hit=True, synthesis_s=0.,
                cached_from_revision=cached.get('cached_from_revision', cached['revision'])))
        else:
            self.pending = self.executor.submit(self._render_over, kind, text, revision,
                                                candidate=self._candidate)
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

    def _render_over(self, kind, text, revision, decision=None, *, candidate=None):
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
        timing = self.speech.request('synthesize', text=spoken)
        audio, rate = np.asarray(timing['audio'], np.float32), timing['rate']
        options = {'voice': dict(compression=self.cfg.voice.compression),
                   'freedv': dict(callsign=self.contact.own_call)}.get(self.waveform.name, {})
        drive = self.cfg.voice.drive
        audio = self.waveform.condition(audio, rate, levels.TX_DRIVE if drive is None else drive, **options)
        duration = len(audio) / RATE
        ceiling = self.voice_key_limit_s - self.cfg.rig.ptt.settle_s
        if self.test and self.waveform.name == 'cw' and tag.mode != 'off':
            # Wording carries the mark, so computer-only CW can take longer.
            # The radio render ceiling and keyer timing are unchanged.
            ceiling = 180.
        if duration > ceiling:
            raise ValueError(f'Over is {duration:.1f}s; shorten it below {ceiling:.1f}s for the key watchdog.')
        return dict(kind=kind, text=spoken, source_text=source_text, tx_mark=tag.record(), watermark=watermark,
                    mark_generation=mark_generation,
                    duration_s=duration, audio=audio, rate=RATE, revision=revision, candidate=candidate,
                    synthesis_s=timing.get('elapsed_s'), conversation_decision=decision)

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
                return self._render_over(kind, reply, revision, decision, candidate=candidate)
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
        self.event('draft', draft={k: v for k, v in result.items() if k != 'audio'})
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

    def take_turn(self):
        """Key an approved over once the other station's is done and all that was received is read."""
        now = time.monotonic()
        if (not self.receiving and self.blocks.qsize() < 4
                and now >= self._quiet_since + self.waveform.pause_s):
            self._approved_at = None
            self.play()
        elif now > self._approved_at + self.APPROVAL_S:
            self._approved_at = None
            self.events.put(dict(kind='notice', text='The other station is still sending. Enter sends your over once it stops.'))

    def play(self, preview=False):
        """Main-thread Enter/preview, or the computer-only simulation pilot.

        Computer mode never instantiates Rig. Radio mode opens output before key,
        uses Rig.key's emission check/watchdog, and releases PTT before stream teardown.
        """
        import sounddevice as sd
        if self.playing is not None or self.draft is None:
            return
        if (self.monitor or self.replay) and not preview:
            raise ValueError('Monitor/replay sessions cannot transmit or play drafts.')
        if not preview:
            self.check_receive()
            if self.receive_failure:
                raise ValueError('Receive failed; restart before sending: ' + self.receive_failure)
            if not self.test and self.rig is None:
                raise ValueError('Radio playback requires an armed rig')
        device = self._playback_device(preview)
        if self.rig is not None and not preview and self.radio_check is not None:
            self.event('prekey_readback', readback=self.radio_check())
        draft = self.draft
        self.output_done.clear()
        playing = dict(draft=draft, preview=preview, started=utc(), token=None, cancelled=False,
                       audio_complete=False)
        self.playing = playing
        audio = draft['audio']
        if self.rig is not None and not preview:
            cap = self.voice_key_limit_s
            frames = max(0, int((cap - self.cfg.rig.ptt.settle_s) * RATE))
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
        callback = playback_callback(audio, submitted=submitted if not preview else None,
            complete=lambda: playing.update(audio_complete=True),
            failed=lambda status: playing.update(audio_status=status), transmit=not preview)
        def finished():
            if self.playing is playing:
                self.output_done.set()
        try:
            quiet.check()
            self.output = sd.OutputStream(device=device, samplerate=RATE,
                channels=1, blocksize=BLOCK, dtype='float32', callback=callback,
                finished_callback=finished)
            if self.rig is not None and not preview:
                # Sideband geometry matters: LSB audio occupies BELOW the dial.
                lo, hi = self.waveform.emission_edges(self.dial_hz)
                token = self.rig.key(Emission(self.dial_hz, lo, hi, power_w=self.tx_power_w,
                    designator=self.waveform.designator, technique=self.waveform.name), why='operator-approved voice over',
                    duration_s=len(audio) / RATE, settle_s=self.cfg.rig.ptt.settle_s, attended=True)
                self.playing['token'] = token
                time.sleep(self.cfg.rig.ptt.settle_s)
            self.output.start()
        except BaseException:
            self.finish_playback(cancelled=True)
            raise

    def finish_playback(self, cancelled=False):
        playing = self.playing
        if playing is None:
            return None
        cancelled = (cancelled or not playing.get('audio_complete', True)
                     or bool(playing.get('audio_status')) or bool(playing.get('truncation')))
        # The line goes down before any PortAudio stop, file or model request.
        failures = []
        if self.rig is not None and not playing['preview']:
            try:
                self.rig.unkey(playing['token'])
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
        draft = playing['draft']
        self.event('preview' if playing['preview'] else 'sent',
            started_utc=playing['started'], ended_utc=utc(), cancelled=cancelled,
            audio_status=playing.get('audio_status', ''), truncation=playing.get('truncation', ''), script=draft['text'],
            cleanup_errors=[str(exc) for exc in failures],
            transmission_mark=draft.get('tx_mark'),
            test=self.test, key_token=asdict(playing['token']) if playing['token'] else None)
        if not cancelled and not playing['preview'] and not playing.get('audio_status'):
            self.contact.sent(draft['kind'])
            self.tx_scripts.append(draft['text'])
            if draft['kind'] not in ('cq', 'fill'):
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
        if failures:
            for extra in failures[1:]:
                failures[0].add_note(str(extra))
            raise failures[0]
        return playing

    def replay_heard(self):
        if not self.latest or self.playing is not None:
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
        record = dict(call=self.contact.partner, report_sent=self.contact.report_sent,
            report_received=heard.report if heard else '', name=heard.name if heard else '',
            qth=heard.qth if heard else '', started_utc=self.contact_started, ended_utc=utc(),
            frequency_hz=self.dial_hz, **self.waveform.logged(self.dial_hz),
            test=self.test, edits=self.edits.copy())
        with (self.directory / 'contacts.jsonl').open('a', encoding='utf-8') as stream:
            stream.write(json.dumps(record) + '\n')
        self.contacts.append(record)
        self._contact_logged = True

    def close(self):
        if self._closed:
            return
        self._closed = True
        self.stop.set()
        failures = []
        def clean(action):
            try:
                action()
                return True
            except BaseException as exc:
                failures.append(exc)
                return False
        clean(lambda: self.finish_playback(cancelled=True))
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
    from hfmodem.caracara.weights import place
    files = [Path(settings.language_model).expanduser()] if settings.language_backend == 'local' else []
    for directory in ((settings.recognition_model, settings.synthesis_model) if waveform != 'cw' else ()):
        files.extend(p for p in Path(directory).expanduser().rglob('*') if p.is_file())
    if waveform == 'freedv':
        files.append(place(settings.freedv_nets))
    result = {}
    for path in files:
        if path.is_file():
            with path.open('rb') as stream:
                result[str(path)] = hashlib.file_digest(stream, 'sha256').hexdigest()
    return result
