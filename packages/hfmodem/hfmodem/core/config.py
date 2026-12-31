# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

"""One file, the whole station.

Before the merge none of the four modems had persistent configuration of any
kind. Every station fact — CAT device, audio device, hamlib model, baud,
callsign, dial — was retyped on each invocation or baked into a shell script,
which is how the same measured codec gain came to be wrong in four places at
once and how three different rig tables acquired three different settle times.

Built on `hfhost.config`'s primitives because they already do the one thing that
matters most here: **an unknown key is an error, not a shrug.** A typo'd key is a
setting that silently did not apply, and on a transmitter that is the difference
between a hot input and a working one.

Everything is validated eagerly at load. The alternative — validating when a
value is first used — means a station comes up, listens for an hour, answers a
call, and only then discovers it cannot key.
"""
from __future__ import annotations

import ipaddress
import os
import sys
import tomllib
import math
import re
from argparse import BooleanOptionalAction
from dataclasses import dataclass, field, replace
from functools import cache
from pathlib import Path
from typing import NamedTuple

from hfhost.config import ConfigError, build_section, choice

from hfmodem.core import band, hamlib, identification, levels, quiet
from hfmodem.core.config_validation import PROTOCOL_VALIDATORS, check_linking_protection, check_station_rig
from hfmodem.core.locator import grid_to_latlon
from hfmodem.core.regulatory import Control, Profile, profile
from hfmodem.core.serialline import same_port
from hfmodem.winlink.session import CLIENT_SID

SCHEMA = 1
MARK_MODES = ("ardop", "vara", "mercury", "data2g", "aether", "ion", "ohf2800", "modem73")
_PEER_CALL = re.compile(r'[A-Za-z0-9]{3,7}(?:-(?:[0-9]|1[0-5]))?')

#: Names the station file for the on-air tools, which take device flags from
#: `tools/onair.sh` and no file of their own. Same contract as CAT_PORT and
#: HAMLIB_BIN: one export in the operator's profile answers every launcher's
#: children at once, including the ones nobody has written yet.
STATION_ENV = "HFMODEM_STATION"

#: Names the Winlink secure-login password, for every tool here that can run a
#: B2F session. Same contract as STATION_ENV: one export in the operator's
#: profile answers every launcher's children at once — and unlike a flag, it is
#: not in the argv every `ps` on the machine can read.
PASSWORD_ENV = "WINLINK_PASSWORD"

#: Set beside a password that somebody typed for one call, so the call can say where it came from.
PASSWORD_TYPED_ENV = "HFMODEM_PASSWORD_TYPED"

#: Where the console, in every mode, looks for that password when the environment names none.
PASSWORD_FILE = Path("~/.winlink-pw").expanduser()

#: The measured working point at this station — FT-891 into a C-Media dongle,
#: rig DATA OUT at 45/100 — is 0.040, holding real traffic at −4 to −8 dBFS peak
#: with nothing railed. The upper bound is 2.5× that, about +8 dB, which puts
#: peaks at the very edge of full scale; anything above it is railing on any
#: chain. It is set here rather than looser specifically to refuse 0.118 and
#: 0.18, two of the four values this station has run at and decoded nothing on.
#:
#: This is a coarse sanity bound and not the real protection. A plausible-looking
#: wrong value passes it, which is why preflight measures the capture and why the
#: standing rule is to verify after setting, every session.
GAIN_RANGE = (0.005, 0.10)


#: What a command line and a station file call each mail system, and its name.
MAIL_SYSTEMS = {"wl": "Winlink", "rp": "RadioPost"}


@dataclass(frozen=True, slots=True)
class Station:
    port: int = 8737
    mycall: str = ""
    grid: str = ""
    #: Where the station is, in degrees, north and east positive: finer than the grid square,
    #: for APRS and the distances the packet monitor shows. Both or neither.
    latitude: float | None = None
    longitude: float | None = None
    name: str = ""
    qth: str = ""
    antenna: str = ""
    weather: str = ""
    #: `local` and `automatic` select different configured profile limits.
    #: `listen = true` delegates replies; the operator remains in control.
    #: No default: the operator selects the setting.
    control: str = ""
    #: Which emission limits to apply. No default — see core.regulatory.
    regulatory: str = ""
    #: Profile-specific settings, e.g. `licence` for part97.
    regulatory_settings: dict = field(default_factory=dict)
    #: A hard interlock, not a preference. False and nothing can key.
    transmit: bool = False
    id_interval_s: float = 540.0
    id_reminder: bool = False
    id_in_mail: bool = False
    id_mode: str = "mode"
    closing_cwid: bool = True
    #: Whether to tell other hfmodem stations: by the mark on the bursts a link opens with
    #: (`core.mark`), sent and looked for, and by channel probes, sent and answered.
    recognize: bool = False
    #: Whether to change modem with a station known to run hfmodem, by ourselves or when it asks.
    upgrade: bool = False
    #: The modes that carry the mark while `recognize` is on. A mode joins the default once a
    #: receiver other than hfmodem's has read its marked bursts.
    mark: tuple = ("ardop",)
    #: What this station calls itself to a Winlink gateway: the name and version
    #: half of the B2F SID, ours by default. The capability letters are not in
    #: here — see `winlink.session._CAPABILITIES`.
    client_sid: str = CLIENT_SID
    #: CW station identity; empty falls back to the effective digital mycall.
    idcall: str = ""
    #: Outgoing Winlink mail; relative paths are based at station.toml.
    #: Empty uses ~/radio/outbox.
    mail_dir: str = ""
    #: The mail system of a call to a station listed for several, or for none: a key of `MAIL_SYSTEMS`.
    mail_system: str = ""

    @property
    def exact(self) -> tuple[float, float] | None:
        return None if self.latitude is None else (self.latitude, self.longitude)

    @property
    def place(self) -> tuple[float, float] | None:
        """Where the station is, or the middle of its grid square."""
        return self.exact or (grid_to_latlon(self.grid) if self.grid else None)


@dataclass(frozen=True, slots=True)
class Ptt:
    backend: str = "rts"
    port: str = ""
    settle_s: float = 0.04
    line: str = "rts"


#: No radio takes longer to switch; a larger `settle_s` is milliseconds typed as seconds.
MAX_SETTLE_S = 1.0

#: The longest `max_key_s` that needs no remark.
LONG_KEY_S = 600.0


#: The TUNE carrier's RF power when the station file names none.
TUNE_POWER_W = 10.0

#: The part of full power below which a radio's own setting is not relied on, where its
#: profile gives no lowest power.
LOWEST_SHARE = .05


@dataclass(frozen=True, slots=True)
class Rig:
    model: str = ""
    cat: str = "yaesu"
    identity: str = ""
    dial_max_age_s: float = 30.0
    max_watts: float | None = None
    host: str = "127.0.0.1"
    port: int = hamlib.RIGCTLD_PORT
    mode: str = "PKTUSB"
    #: The CHANNEL CENTRE, as a gateway list publishes it. The dial is derived.
    centre_hz: int = 0
    max_key_s: float = 30.0
    voice_max_key_s: float = 180.0
    tune_max_key_s: float = 20.0
    #: PEP the transmitter is set to, in watts. The part97 profile requires it
    #: for segments with a specific power ceiling. Without this setting there
    #: was no way to supply power, so the profile refused every protocol on 30 m.
    power_w: float | None = None
    #: The most RF power, in watts, anything here sets the rig to. A request above it
    #: sets this instead and says so; a rig found above it at session start is lowered.
    power_clamp_w: float | None = None
    #: The most RF power of the slow beacon modes, WSPR and OHFD, and what they use where
    #: `power_w` is not lower. `power_clamp_w` holds for them too.
    beacon_clamp_w: float = 5.0
    #: The RF power of a TUNE carrier, held to `power_clamp_w` like any other.
    tune_power_w: float = TUNE_POWER_W
    #: The receiver's audio passband, lo and hi Hz: what a monitor on this rig
    #: can hear, read off its SSB filter. Nothing sends it to the radio.
    filter_hz: tuple[int, int] = (300, 2900)
    #: What each output line of the CAT port is held at: "high", "low", or "" for as it opens.
    cat_rts: str = ""
    cat_dtr: str = ""
    ptt: Ptt = field(default_factory=Ptt)
    auto_rf_gain: bool = False
    rx_width: str = "fixed"

    @property
    def dial_hz(self) -> int:
        return band.dial_hz(self.centre_hz)


@dataclass(frozen=True, slots=True)
class Audio:
    input: str = ""
    output: str = ""
    rate: int = 48000
    blocksize: int = 128
    latency: str = "low"
    wasapi_mode: str = "exclusive"
    wasapi_auto_convert: bool = False
    #: From core.levels, not retyped. A second definition of this number inside
    #: the ratchet's own scan path is how it came to be wrong in four places — and
    #: the ratchet missed this one, because it looks for an ALL-CAPS name.
    input_gain: float = levels.WORKING_POINT
    #: From core.levels for the same reason input_gain is: one transmit level for
    #: one interface, not one per protocol.
    tx_drive: float = levels.TX_DRIVE
    tx_latency_ms: float | None = None
    capture_dir: str = ""


def chain_drive(audio: "Audio | ChainAudio | None", preset: str = "") -> float | None:
    """A station audio section's output level for `preset` ("p3", "p4"): the
    preset's own figure, else its tx_drive; None when the section sets neither."""
    value = getattr(audio, f"{preset}_drive", None) if preset else None
    return getattr(audio, "tx_drive", None) if value is None else value


#: PACTOR-1's share of the drive where the chain names none: the share every
#: acquired flight keyed, under an entry at tx_drive 0.6.
P1_SHARE = 0.6


def chain_p1_share(audio: "Audio | ChainAudio | None") -> float:
    """PACTOR-1's share of the drive, a ratio to the entry and not an output
    level: the chain's p1_drive, else P1_SHARE."""
    value = getattr(audio, "p1_drive", None)
    if value is None:
        return P1_SHARE
    if not 0 < value <= 1:
        raise ValueError(f"p1_drive {value} is not in (0, 1]: PACTOR-1 would key over silence")
    return value


@dataclass(frozen=True, slots=True)
class ChainAudio:
    """Selected non-mobile chain. None means unmeasured or unconfigured."""
    input: str = ""
    output: str = ""
    rate: int = 48000
    blocksize: int = 128
    latency: str = "low"
    wasapi_mode: str = "exclusive"
    wasapi_auto_convert: bool = False
    input_gain: float | None = None
    gain_range: tuple[float, float] | None = None
    tx_drive: float | None = None
    #: The codec output volume the drives were measured at; None reads as 1.0.
    codec_output: float | None = None
    p1_drive: float | None = None
    p3_drive: float | None = None
    p4_drive: float | None = None
    rx_floor_dbfs: float | None = None
    rx_hot_rms: float = 0.30
    rx_silent_rms: float = 0.001
    peak_limit_dbfs: float = -3.0
    peak_target_dbfs: float = -6.0
    tx_latency_ms: float | None = None
    capture_dir: str = ""
    calibration_status: str = "UNMEASURED"
    calibration_evidence: str = ""
    # Signed residual after the existing TX latency correction, scoped to P4.
    p4_answer_residual_ms: float = 0.0
    p4_answer_residual_evidence: str = ""

    def drive_for(self, preset: str = "", override: float | None = None) -> float:
        value = override if override is not None else chain_drive(self, preset)
        if value is None:
            warn_config("selected audio chain has no tx_drive; using provisional playback drive 0.6")
            value = levels.TX_DRIVE
        return _unit_interval(value, "tx_drive")


#: `answer_cipher_modes` values by protocol; the cipher modules of VARA and ARDOP map theirs to modes.
ANSWER_CIPHER_MODES = {
    "vara": ("none", "obfuscated", "all"),
    "pactor": ("none", "all"),
    "ardop": ("none", "all"),
}


WMHI_PROTOCOLS = ("vara", "ardop", "mercury", "data2g", "aether", "ion", "ohf2800", "modem73", "pactor")


@dataclass(frozen=True, slots=True)
class Wmhi:
    """One Winlink Modem Host Interface over several modes, which answer on one frequency."""
    #: The control port; the data port is the next one. 0 leaves it closed.
    port: int = 0
    #: Which of the enabled modes answer there; empty is all that have WMHI.
    modes: tuple = ()
    #: The mode a host's CONNECT uses until it names another; empty is the first of `modes`.
    calls_in: str = ""


@dataclass(frozen=True, slots=True)
class ProtocolConfig:
    enabled: bool = False
    host: str = ""
    cmd_port: int = 0
    data_port: int = 0
    # vara only: the KISS port, which VARA chat's advanced beacons use; 0 leaves it closed.
    kiss_port: int = 0
    # vara, ardop, mercury, data2g, aether, ion, ohf2800 and modem73 only: the control port of the Winlink Modem
    # Host Interface; its data port is the next one. 0 leaves it closed.
    wmhi_port: int = 0
    # vara only: whether the link-setup marks this station high speed capable.
    high_speed: bool = True
    # vara, pactor and ardop only: the encrypted links this station answers: "none", "all",
    # or for vara "obfuscated" (mode 1).
    answer_cipher_modes: str = "none"
    wide: bool = False
    # VARA chat opt-in export root; relative to station.toml. Empty disables hosting.
    bbs_directory: str = ""
    # vara only: a table bank directory, relative to station.toml. Empty keeps the built-in tables.
    table_bank: str = ""
    # vara only: per-peer bank directories for outbound links kestrel_connect flies, by callsign.
    table_banks: dict = field(default_factory=dict)
    port: int = 0
    pty: str = ""
    # pactor only: whether the PTC answers calls while no program is attached to it.
    answers_alone: bool = True
    # Private broker credential for a supervised Windows TCP/serial adapter. This is
    # a file path, never the secret itself in configuration/descriptions.
    auth_token_file: str = ""
    bandwidth: str = ""
    listen: bool = False
    # bateleur with host = "s5066": the modem mode the node starts in
    # ("110 1200L" and the like); its address is ``addresses``' one.
    mode: str = ""
    # ALE only ([protocols.ale]): the station's own addresses, the channels
    # it scans as dial frequencies in Hz (as ALE channel lists publish them),
    # how fast it scans, and how long a quiet link lasts (0: until hung up).
    addresses: tuple = ()
    channels: tuple = ()
    scan_rate: float = 2.0
    activity_s: float = 30.0
    sound_s: float = 0.0
    # A sound invites calls and the station stays to hear them (TIS), or
    # declines them and scans on (TWAS).
    sound_invites: bool = True
    # The nets it belongs to: {address, member, slot} each — the net's
    # address, the station's own address it answers with, its slot.
    nets: tuple = ()
    # Linking protection (MIL-STD-188-141B appendix B): 0 off, 1 AL-1,
    # 2 AL-2, and the 56-bit key as 14 hex digits.
    lp_level: int = 0
    lp_key: str = ""
    # A network's operating conventions over the standard's defaults:
    # "hflink" for the amateur ALE network's (bateleur.ale.hflink: its nets
    # answered, 15 s calls, a six-minute idle link). With it,
    # ``base`` sounds each hour on ``pilot_channels`` (dial frequencies in
    # Hz, among ``channels``; empty: all of them).
    conventions: str = ""
    base: bool = False
    pilot_channels: tuple = ()
    # ALE: directories of who is on the air (bateleur.ale.directory), as
    # URLs or files; "default" is the monitoring list. Read in the
    # background at start; the host port then says who a station is.
    directory: tuple = ()
    # Selcall only ([protocols.selcall]): ``addresses`` are its own, one of
    # four digits and/or one of six; the dot pattern ahead of a call (2 s
    # for a radio sitting on the channel, 6 or more for scanning ones); an
    # acknowledgment call answered to calls that ask; and 1870 Hz sent as 0
    # rather than 1 (an inverted sideband somewhere).
    dots_s: float = 6.0
    emergency: bool = False
    acknowledge: bool = False
    invert: bool = False
    options: dict = field(default_factory=dict)

    @property
    def arqbw(self) -> str:
        token = str(self.bandwidth).upper()
        return token + 'MAX' if token.isdigit() else token


@dataclass(frozen=True, slots=True)
class Models:
    memory_gb: float = 48.0


@dataclass(frozen=True, slots=True)
class Voice:
    # Speech models are local paths; language_model is a path or endpoint model ID.
    worker_python: str = ""
    recognition_model: str = ""
    synthesis_model: str = ""
    synthesis_backend: str = "kokoro"
    synthesis_voice: str = "am_michael"
    synthesis_speaker: int = 5
    mic: str | None = None         # empty: default input, unset: no local microphone
    freedv_nets: str = ""           # empty: the nets hfcaracara installs
    language_model: str = ""
    language_backend: str = "local"
    language_base_url: str = "https://api.openai.com/v1"
    language_api_key_env: str = "OPENAI_API_KEY"
    language_timeout_s: float = 30.0
    language_max_tokens: int = 2048
    language_token_parameter: str = "max_completion_tokens"
    llama_server: str = "llama-server"
    drive: float | None = None      # peak; None follows the station's transmit drive
    compression: str = "soft"
    phonetics: str = "nato"
    speed: float = 1.05
    vad_threshold: float = 0.5
    silence_s: float = 0.8
    preroll_s: float = 0.32
    max_over_s: float = 25.0
    voice_agc: int = 2
    id_mode: str = "voice"
    exchange: tuple[str, ...] = ("report", "location")

    def __post_init__(self):
        if self.mic is not None and (not isinstance(self.mic, str) or any(ord(c) < 32 for c in self.mic)):
            raise ConfigError('[voice] mic must be an input name or an empty string')
        choice(self.language_backend, ('local', 'openai'), '[voice]', 'language_backend')
        choice(self.language_token_parameter, ('max_completion_tokens', 'max_tokens'),
               '[voice]', 'language_token_parameter')
        if (isinstance(self.language_timeout_s, bool) or
                not isinstance(self.language_timeout_s, (int, float)) or
                not math.isfinite(self.language_timeout_s) or self.language_timeout_s <= 0):
            raise ConfigError('[voice] language_timeout_s must be finite and positive')
        if type(self.language_max_tokens) is not int or self.language_max_tokens <= 0:
            raise ConfigError('[voice] language_max_tokens must be a positive integer')
        for name in ('language_model', 'language_base_url', 'language_api_key_env'):
            value = getattr(self, name)
            if not isinstance(value, str) or any(ord(c) < 32 or ord(c) == 127 for c in value):
                raise ConfigError(f'[voice] {name} must be a string without control characters')
        if self.language_backend == 'openai':
            from urllib.parse import urlsplit
            try:
                url = urlsplit(self.language_base_url)
                valid = (url.scheme in ('http', 'https') and url.hostname and
                         url.username is None and url.password is None and not url.query and not url.fragment and
                         not any(c.isspace() for c in self.language_base_url) and
                         (url.port is None or url.port > 0))
            except ValueError:
                valid = False
            if not valid:
                raise ConfigError('[voice] language_base_url must be an HTTP(S) API base URL without credentials, query or fragment')
            if not self.language_model.strip():
                raise ConfigError('[voice] language_model must name an endpoint model')


@dataclass(frozen=True, slots=True)
class Desk:
    adif_dir: str = ""
    #: This computer's home-network address, to open the console there too; its key is then asked for.
    lan_address: str = ""


@dataclass(frozen=True, slots=True)
class BBSReference:
    config: str = ""

    def __post_init__(self):
        if not isinstance(self.config, str) or '\x00' in self.config:
            raise ConfigError('[bbs] config must be a path string without NUL')


@dataclass(frozen=True, slots=True)
class Beacon:
    #: The least time, in minutes, between automatic beacons on a band, hopping too.
    min_interval_min: int = 15

    def __post_init__(self):
        if (isinstance(self.min_interval_min, bool) or not isinstance(self.min_interval_min, int)
                or self.min_interval_min < 5):
            raise ConfigError('[beacon] min_interval_min must be a whole number of minutes, 5 or more')


@dataclass(frozen=True, slots=True)
class FreeDVReporter:
    section = 'freedv_reporter'
    report: bool = False
    message: str = ''

    def __post_init__(self):
        if type(self.report) is not bool:
            raise ConfigError(f'[{self.section}] report must be true or false')
        if not isinstance(self.message, str) or not self.message.isprintable():
            raise ConfigError(f'[{self.section}] message must be one line of text')


@dataclass(frozen=True, slots=True)
class HamDV(FreeDVReporter):
    section = 'hamdv'

    def __post_init__(self):
        FreeDVReporter.__post_init__(self)
        if len(self.message) > 100:
            raise ConfigError('[hamdv] message must be 100 characters or fewer')


@dataclass(frozen=True, slots=True)
class PSKReporter:
    """Telling pskreporter.info which stations this one hears. Off unless `report` is set."""
    report: bool = False
    #: The receiving antenna in a few words, shown publicly beside the reports.
    antenna: str = ''
    #: The name the reports give their program; empty is hfmodem and its version.
    software: str = ''

    def __post_init__(self):
        if type(self.report) is not bool:
            raise ConfigError('[pskreporter] report must be true or false')
        for name in ('antenna', 'software'):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.isprintable() or len(value.encode()) > 254:
                raise ConfigError(f'[pskreporter] {name} must be one line of at most 254 bytes')


@dataclass(frozen=True, slots=True)
class WSPRnet:
    """Telling wsprnet.org which WSPR stations this one hears. Off unless `report` is set."""
    report: bool = False

    def __post_init__(self):
        if type(self.report) is not bool:
            raise ConfigError('[wsprnet] report must be true or false')


@dataclass(frozen=True, slots=True)
class OhfdOrg:
    """Telling ohfd.org that this station listens for OHFD, and what it hears. Off unless `report` is set."""
    report: bool = False
    #: A page about the station, for the directory to link to.
    url: str = ''

    def __post_init__(self):
        if type(self.report) is not bool:
            raise ConfigError('[ohfd_org] report must be true or false')
        if self.url and not (type(self.url) is str and len(self.url) <= 200 and re.fullmatch(r'https://[^\s/]+\.[^\s]+', self.url)):
            raise ConfigError('[ohfd_org] url must be an https:// address of at most 200 characters')


@dataclass(frozen=True, slots=True)
class Aprs:
    """What `console packet` puts in the APRS reports it sends. None of it turns sending on."""
    comment: str = 'hfmodem'
    #: Its table and code: a house, for a fixed station.
    symbol: str = '/-'
    #: The digipeaters asked to pass it on: a gateway to other bands, and one wide-area hop.
    path: tuple = ('GATE', 'WIDE1-1')
    band: int = 30
    every_min: float = 30
    #: Whether messages to this station are acknowledged while `console packet` runs.
    acknowledge: bool = False

    def __post_init__(self):
        if not isinstance(self.path, (list, tuple)) or not all(isinstance(p, str) for p in self.path) or len(self.path) > 8:
            raise ConfigError('[aprs] path must be a list of at most 8 callsigns or aliases')
        object.__setattr__(self, 'path', tuple(self.path))
        for name in ('comment', 'symbol'):
            if not isinstance(getattr(self, name), str):
                raise ConfigError(f'[aprs] {name} must be text')
        if type(self.band) is not int:
            raise ConfigError('[aprs] band must be a band in metres')
        if type(self.acknowledge) is not bool:
            raise ConfigError('[aprs] acknowledge must be true or false')
        if type(self.every_min) not in (int, float) or not 10 <= self.every_min <= 1440:
            raise ConfigError('[aprs] every_min must be between 10 and 1440 minutes')


@dataclass(frozen=True, slots=True)
class RBN:
    """The DX cluster node whose Reverse Beacon Network spots are read."""
    node: str = 'dxc.nc7j.com:7373'
    #: Added to the callsign for the login, which keeps its own settings on the node.
    suffix: int = 9

    def __post_init__(self):
        host, _, port = self.node.rpartition(':') if isinstance(self.node, str) else ('', '', '')
        if not host or not host.isprintable() or ' ' in host or not port.isdecimal() or not 0 < int(port) < 65536:
            raise ConfigError('[rbn] node must be a host and a port, such as "dxc.nc7j.com:7373"')
        if type(self.suffix) is not int or not 0 < self.suffix < 100:
            raise ConfigError('[rbn] suffix must be a whole number from 1 to 99')

    @property
    def address(self):
        host, _, port = self.node.rpartition(':')
        return host, int(port)


@dataclass(frozen=True, slots=True)
class Recording:
    policy: str = "everything"

    def __post_init__(self):
        choice(self.policy, ("off", "contacts", "everything"), "[recording]", "policy")


ANSWER_WIDTHS = (500, 1200, 1500, 2000, 2300, 2400, 2450, 2750, 2800)
LISTENER_SERVICES = ("sense", "chat", "bbs", "mail", "radiopost")


@dataclass(frozen=True, slots=True)
class Listener:
    #: How long a caller of the plain call has to say what they want before the
    #: station greets them. Unset, each mode has its own limit.
    answer_wait_s: float | None = None
    #: What each SSID of the station's call is for; "sense" works it out from
    #: what the caller sends, as the plain call always does.
    services: dict[str, str] = field(default_factory=lambda: {'10': 'mail', '5': 'radiopost'})
    #: A link that carries nothing either way for this long is ended; 0 leaves it up.
    idle_s: float = 900.0
    #: Answer a call that arrives before the last contact's closing CW ID is sent;
    #: the ID then follows the new contact, or keys at the ID interval if sooner.
    answer_before_id: bool = False
    #: The modes `console chat` listens and answers in at the start; none named selects every mode.
    modes: tuple[str, ...] = ()
    answer_bw: int | None = None

    def __post_init__(self):
        if self.answer_bw is not None and (type(self.answer_bw) is not int or self.answer_bw not in ANSWER_WIDTHS):
            raise ConfigError(f'[listener] answer_bw must be one of {ANSWER_WIDTHS} in Hz')
        if (isinstance(self.modes, str) or not isinstance(self.modes, (list, tuple))
                or not all(isinstance(mode, str) for mode in self.modes)):
            raise ConfigError('[listener] modes must be a list, such as ["vara", "ardop"]')
        if self.modes:
            from hfmodem.contact.chat_channels import mode_list
            try:
                object.__setattr__(self, 'modes', mode_list(','.join(self.modes)))
            except ValueError as error:
                raise ConfigError(f'[listener] modes: {error}') from None
        if type(self.answer_before_id) is not bool:
            raise ConfigError('[listener] answer_before_id must be true or false')
        if (isinstance(self.idle_s, bool) or not isinstance(self.idle_s, (int, float))
                or not math.isfinite(self.idle_s) or self.idle_s < 0):
            raise ConfigError('[listener] idle_s must be finite and nonnegative')
        if not isinstance(self.services, dict):
            raise ConfigError('[listener.services] must be a table of SSID = service')
        for ssid, service in self.services.items():
            if not re.fullmatch(r'[1-9]|1[0-5]|[A-Z]', ssid):
                raise ConfigError(f'[listener.services] {ssid}: an SSID is 1 to 15 or one capital letter')
            choice(service, LISTENER_SERVICES, "[listener.services]", ssid)
        if self.answer_wait_s is not None and (
                isinstance(self.answer_wait_s, bool) or not isinstance(self.answer_wait_s, (int, float))
                or not math.isfinite(self.answer_wait_s) or self.answer_wait_s < 0):
            raise ConfigError('[listener] answer_wait_s must be finite and nonnegative')


@dataclass(frozen=True, slots=True)
class InternetMail:
    address: str
    smtp_host: str
    imap_host: str
    smtp_port: int = 465
    imap_port: int = 993
    username: str = ''
    display_name: str = ''
    password_file: str = ''
    password_env: str = ''
    authserv_id: str = ''

    def __post_init__(self):
        if self.authserv_id != '' and (not isinstance(self.authserv_id, str)
                                      or not re.fullmatch('[A-Za-z0-9.-]+', self.authserv_id)):
            raise ConfigError('[mail.internet] authserv_id must name the receiving mail server')
        from ..mailroom.address import internet_address
        for key in ('address', 'username', 'display_name', 'password_file', 'password_env'):
            value = getattr(self, key)
            if not isinstance(value, str) or value and not value.isprintable():
                raise ConfigError(f'[mail.internet] {key} must be one line of text')
        try:
            internet_address(self.address)
        except ValueError:
            raise ConfigError('[mail.internet] address must be name@domain') from None
        for host in (self.smtp_host, self.imap_host):
            if not isinstance(host, str) or not re.fullmatch('[A-Za-z0-9.-]+', host):
                raise ConfigError('[mail.internet] give server names in smtp_host and imap_host')
        for port in (self.smtp_port, self.imap_port):
            if type(port) is not int or not 1 <= port <= 65535:
                raise ConfigError('[mail.internet] ports must be whole numbers from 1 to 65535')
        if bool(self.password_file) == bool(self.password_env):
            raise ConfigError('[mail.internet] set exactly one of password_file and password_env')
        if self.password_env and not re.fullmatch('[A-Za-z_][A-Za-z_0-9]*', self.password_env):
            raise ConfigError('[mail.internet] password_env must name an environment variable')


@dataclass(frozen=True, slots=True)
class Reticulum:
    name: str
    dial_hz: int = 0
    mode: str = 'auto'
    hfmodem: tuple[str, ...] = ()
    open: tuple[str, ...] = ()
    via: str = ''
    node: bool = False

    def __post_init__(self):
        from ..mailroom.address import parse, show
        if not isinstance(self.name, str) or not self.name.strip() or not self.name.isprintable() or len(self.name.encode()) > 96:
            raise ConfigError('[mail.lx] name takes 1 to 96 printable UTF-8 bytes')
        if self.mode not in ('auto', 'private', 'open', 'plain'):
            raise ConfigError('[mail.lx] mode takes auto, private, open or plain')
        if type(self.dial_hz) is not int or self.dial_hz < 0 or type(self.node) is not bool:
            raise ConfigError('[mail.lx] give dial_hz in whole Hz and node as true or false')
        if (not all(isinstance(v, (tuple, list)) for v in (self.hfmodem, self.open))
                or not isinstance(self.via, str)):
            raise ConfigError('[mail.lx] hfmodem and open take lists and via takes one node address')
        try:
            for value in (*self.hfmodem, *self.open, *((self.via,) if self.via else ())):
                if not isinstance(value, str) or parse(value).net != 'lx':
                    raise ValueError
        except ValueError:
            raise ConfigError('[mail.lx] use lx: and 32 hex digits for each address') from None
        for name in ('hfmodem', 'open'):
            object.__setattr__(self, name, tuple(show(parse(v)) for v in getattr(self, name)))
        if set(self.hfmodem) & set(self.open):
            raise ConfigError('[mail.lx] list each address under hfmodem or open, not both')
        if self.via and self.mode == 'plain':
            raise ConfigError('[mail.lx] plain contacts are direct only')


@dataclass(frozen=True, slots=True)
class Mail:
    email_via: list[str] = field(default_factory=list)
    country: str = ''
    carry: dict = field(default_factory=dict)
    internet: InternetMail | None = None
    lx: Reticulum | None = None

    def __post_init__(self):
        from ..mailroom.address import NETWORKS, SERVICES
        if not isinstance(self.email_via, list) or any(not isinstance(v, str) or v not in SERVICES for v in self.email_via):
            raise ConfigError('[mail] email_via must be a list of rp, wl, chat or internet')
        if 'internet' in self.email_via and self.internet is None:
            raise ConfigError('Set up [mail.internet] before adding internet to [mail] email_via')
        if not isinstance(self.country, str) or self.country and not re.fullmatch('[A-Z]{2}', self.country):
            raise ConfigError('[mail] country must be a two-letter code such as US or GB')
        if not isinstance(self.carry, dict) or self.carry.keys() - {'from', 'to'}:
            raise ConfigError('[mail.carry] takes only from and to')
        for key, values in self.carry.items():
            if not isinstance(values, list) or not all(isinstance(v, str) for v in values):
                raise ConfigError(f'[mail.carry] {key} must be a list of strings')
        if any(net not in NETWORKS for net in self.carry.get('to', ())):
            raise ConfigError('[mail.carry] to takes ' + ', '.join(NETWORKS))
        if self.carry.get('from'):
            from ..mailroom.address import parse
            for value in self.carry['from']:
                if value != 'board':
                    try:
                        parse(value)
                    except ValueError as error:
                        raise ConfigError(f'[mail.carry] from: {error}') from None


@dataclass(frozen=True, slots=True)
class HeldMail:
    """Mail taken from one caller for another station to collect. Off without `calls`."""
    #: The callsigns to hold for; `anyone` among them holds for every callsign.
    calls: tuple[str, ...] = ()
    #: Compressed, as it is sent over the air.
    max_message_kb: int = 120
    #: How old a message may be, by its own date, when it is offered.
    max_age_days: int = 60
    keep_days: int = 30
    space_mb: int = 20
    #: Waiting at once, however small.
    max_messages: int = 200
    #: Mail for a call without an SSID goes to whichever of its SSIDs calls.
    any_ssid: bool = True
    rp_max_message_kb: int = 64
    mailboxes: tuple[str, ...] = ()

    @property
    def winlink(self):
        return bool(self.calls or any(s.startswith('wl:') for s in self.mailboxes))

    def serves(self, box):
        from ..mailroom.address import show
        return show(box) in self.mailboxes or (box.net in ('wl', 'chat') and (
            self.anyone or box.name in self.calls or box.name.partition('-')[0] in self.calls))

    def holding(self, box):
        from ..mailroom.address import Holding
        return Holding(box, self.max_messages, self.space_mb * 1024**2, self.keep_days)

    def __post_init__(self):
        from ..mailroom.address import parse, show
        if not isinstance(self.mailboxes, (tuple, list)) or not all(isinstance(x, str) for x in self.mailboxes):
            raise ConfigError('[held_mail] mailboxes must be a list of mailbox addresses')
        try:
            object.__setattr__(self, 'mailboxes', tuple(dict.fromkeys(show(parse(x)) for x in self.mailboxes)))
        except ValueError as error:
            raise ConfigError(f'[held_mail] mailboxes {error}') from None
        calls = [self.calls] if isinstance(self.calls, str) else self.calls
        if not isinstance(calls, (list, tuple)) or not all(
                isinstance(call, str) and re.fullmatch(r'[A-Za-z0-9/-]+', call) for call in calls):
            raise ConfigError('[held_mail] calls must be a list of callsigns, "anyone" among them or alone')
        # K1ABC-07 is K1ABC-7, and K1ABC-0 is K1ABC.
        object.__setattr__(self, 'calls', tuple(dict.fromkeys(
            re.sub(r'-0$', '', re.sub(r'-0(?=[0-9]$)', '-', call.upper())) for call in calls)))
        for name in ('max_message_kb', 'max_age_days', 'keep_days', 'space_mb', 'max_messages'):
            value = getattr(self, name)
            if type(value) is not int or value < 1:
                raise ConfigError(f'[held_mail] {name} must be a whole number, 1 or more')
        if type(self.rp_max_message_kb) is not int or not 64 <= self.rp_max_message_kb <= 1024:
            raise ConfigError('[held_mail] rp_max_message_kb must be a whole number from 64 to 1024')
        if not isinstance(self.any_ssid, bool):
            raise ConfigError('[held_mail] any_ssid must be true or false')

    @property
    def anyone(self) -> bool:
        return 'ANYONE' in self.calls

    @property
    def named(self) -> tuple[str, ...]:
        return tuple(call for call in self.calls if call != 'ANYONE')


@dataclass(frozen=True, slots=True)
class TxLevel:
    """Peak at the codec on the last step below ALC."""
    tx_level_dbfs: float
    tx_level_power_w: float
    tx_level_band_m: int | None = None
    tx_level_volume_db: float | None = None
    tx_level_date: str = ""

    def __post_init__(self):
        if not all(type(v) in (int, float) for v in (self.tx_level_dbfs, self.tx_level_power_w)):
            raise ConfigError("tx_level_dbfs and tx_level_power_w must be numbers")
        if not (-160 <= self.tx_level_dbfs <= 0 and 0 < self.tx_level_power_w <= 1e6):
            raise ConfigError("tx_level_dbfs must be in [-160, 0] and tx_level_power_w positive")
        if self.tx_level_band_m is not None and (type(self.tx_level_band_m) is not int or self.tx_level_band_m <= 0):
            raise ConfigError("tx_level_band_m must be positive")
        if self.tx_level_volume_db is not None and (
                type(self.tx_level_volume_db) not in (float, int) or not math.isfinite(self.tx_level_volume_db)):
            raise ConfigError("tx_level_volume_db must be finite")

    def target(self, watts):
        if watts is None or not 0 < watts < self.tx_level_power_w:
            return self.tx_level_dbfs
        return self.tx_level_dbfs + 10 * math.log10(watts / self.tx_level_power_w)


@dataclass(frozen=True, slots=True)
class LowPower:
    """How the RF power follows the transmit audio on one band, with the radio at its lowest setting."""
    band_m: int
    #: What the radio read its power setting as.
    setting_w: float
    #: The peak at the codec that gives 1 W. Power follows it dB for dB from `most_w` down to `least_w`.
    one_watt_dbfs: float
    most_w: float
    least_w: float
    volume_db: float
    output: str
    date: str = ""
    #: "radio" for its own meter, "typed" for readings somebody took.
    meter: str = "radio"
    #: How far the power sent is likely to be off, or None where it was not worked out.
    error_db: float | None = None

    def __post_init__(self):
        for name in ("band_m", "setting_w", "one_watt_dbfs", "most_w", "least_w", "volume_db"):
            value = getattr(self, name)
            if type(value) not in (int, float) or not math.isfinite(value):
                raise ConfigError(f"low_power: {name} must be a number")
        if not 0 < self.least_w <= self.most_w or self.band_m <= 0 or self.setting_w < 0:
            raise ConfigError("low_power: band_m, most_w and least_w must be positive, least_w the smaller")
        if self.error_db is not None and not (type(self.error_db) in (int, float) and 0 <= self.error_db < 10):
            raise ConfigError("low_power: error_db must be a number of dB")

    def level_dbfs(self, watts):
        return self.one_watt_dbfs + 10 * math.log10(watts)


# −49 dBFS at 40 W on 40 m; at 50 W on 20 m the ALC begins to move just above this.
_FTDX10_USB_LEVEL = TxLevel(-49. + 10 * math.log10(50 / 40), 50.)
_READ_VOLUME = object()


@dataclass(frozen=True, slots=True)
class StationConfig:
    station: Station
    rig: Rig
    audio: Audio | ChainAudio
    protocols: dict[str, ProtocolConfig]
    selected_rig: str = "ft891"
    rig_source: str = "default"
    audio_chain: str = "ft891_external"
    resolved_profile: dict = field(default_factory=dict)
    resolution_sources: dict = field(default_factory=dict)
    audio_calibration: dict = field(default_factory=dict)
    voice: Voice = field(default_factory=Voice)
    models: Models = field(default_factory=Models)
    desk: Desk = field(default_factory=Desk)
    bbs: BBSReference = field(default_factory=BBSReference)
    recording: Recording = field(default_factory=Recording)
    beacon: Beacon = field(default_factory=Beacon)
    listener: Listener = field(default_factory=Listener)
    mail: Mail = field(default_factory=Mail)
    held_mail: HeldMail = field(default_factory=HeldMail)
    freedv_reporter: FreeDVReporter = field(default_factory=FreeDVReporter)
    hamdv: HamDV = field(default_factory=HamDV)
    pskreporter: PSKReporter = field(default_factory=PSKReporter)
    wsprnet: WSPRnet = field(default_factory=WSPRnet)
    ohfd_org: OhfdOrg = field(default_factory=OhfdOrg)
    rbn: RBN = field(default_factory=RBN)
    aprs: Aprs = field(default_factory=Aprs)
    wmhi: Wmhi = field(default_factory=Wmhi)
    measured_tx_level: TxLevel | None = None
    low_power: tuple[LowPower, ...] = ()

    @property
    def settle_setting(self):
        if self.selected_rig == "generic" or (
                self.selected_rig == "ft891" and self.resolution_sources.get("settle") != "station-toml"):
            return "[rig.ptt] settle_s"
        if self.resolved_profile.get("ptt_backend") == "cat":
            return None
        return f"[rig.profiles.{self.selected_rig}] settle"

    @property
    def tx_level(self):
        from .volume import is_usb_codec
        if self.measured_tx_level is not None:
            return self.measured_tx_level
        if self.selected_rig == "ftdx10" and is_usb_codec(self.audio.output):
            return _FTDX10_USB_LEVEL
        return None

    @property
    def automatic_drive(self):
        return (self.tx_level is not None and "tx_drive" not in self.resolution_sources
                and (isinstance(self.audio, Audio) or self.audio.tx_drive is None))

    def drive_setting(self, preset):
        key = f"{preset}_drive"
        return key if getattr(self.audio, key, self.audio_calibration.get(key)) is not None else "tx_drive"

    def contact_drive(self, override=None, *, preset="", volume_db=_READ_VOLUME, power_w=None, warn=None):
        """Resolve one playback peak before the first key-down."""
        warn = warn or warn_config
        setting = self.drive_setting(preset)
        value = override if override is not None else getattr(self.audio, setting, self.audio_calibration.get(setting))
        level = self.tx_level
        if level is None:
            return self.audio.drive_for(preset, override) if isinstance(self.audio, ChainAudio) else value
        if setting == "tx_drive" and override is None and self.automatic_drive:
            value = None
        if volume_db is _READ_VOLUME:
            from .volume import output_db
            volume_db = output_db(self.audio.output)
        if volume_db is None or not math.isfinite(volume_db):
            from .volume import unread
            warn(f"{unread(self.audio.output)}. Keeping the playback drive. Check ALC.")
            return levels.TX_DRIVE if value is None else value
        target = level.target(self.declared_power_w if power_w is None else power_w)
        drive = levels.drive_for_target(target, volume_db)
        if value is not None:
            if value > drive:
                warn(f"Drive {value:g} exceeds the ALC threshold. Use {setting} = {drive:.4g}.")
            return value
        if target > volume_db:
            warn(f"Drive 1.0 falls {target - volume_db:.1f} dB short of the target.")
        return drive

    def monitored_drive(self, previous=None, *, volume_db=_READ_VOLUME):
        """Report a changed drive warning once, including the initial reading."""
        messages = []
        drive = self.contact_drive(volume_db=volume_db, warn=messages.append)
        notice = messages[0] if messages else None
        if notice and notice != previous:
            warn_config(notice)
        return drive, notice

    def require_audio(self, operation: str, *, input=False, output=False,
                      drive=False, floor=False, preset="", drive_override=None) -> None:
        """Warn on missing calibration; require a name only for needed devices."""
        missing = [key for key, needed in (("input", input), ("output", output))
                   if needed and not getattr(self.audio, key, None)]
        advisory = []
        if floor and getattr(self.audio, "rx_floor_dbfs", None) is None:
            advisory.append("rx_floor_dbfs")
        if drive and isinstance(self.audio, ChainAudio):
            if drive_override is not None:
                _unit_interval(drive_override, "tx_drive")
            elif (getattr(self.audio, f"{preset}_drive", None) is None
                  and self.audio.tx_drive is None and self.tx_level is None):
                advisory.append("tx_drive")
        if advisory or missing:
            warn_config(f"{operation}: incomplete {self.selected_rig.upper()} audio configuration "
                        f"[audio.chains.{self.audio_chain}]: missing "
                        + ", ".join(missing + advisory) + "; continuing with provisional calibration")
        if missing:
            raise ConfigError(f"{operation}: device cannot be named: " + ", ".join(missing))

    @property
    def control(self) -> Control:
        return Control(self.station.control)

    @property
    def profile(self) -> Profile:
        applied = self._profile()
        if applied.name != self.station.regulatory:
            warn_unlimited(applied.because)
        return applied

    def _profile(self) -> Profile:
        name, settings = self.station.regulatory, self.station.regulatory_settings
        if name == "part97" and not settings.get("licence"):
            return profile("unregulated", because="part97 without a licence class ([station] licence) "
                                                  "selects no data segments or power ceilings")
        key = {"part97": "licence", "unregulated": "because"}.get(name)
        return profile(name, **({key: settings.get(key, "")} if key else {}))

    @property
    def full_scale_w(self) -> float:
        """The watts RFPOWER 1.0 stands for: `[rig] max_watts`, else the rig profile's, else 100."""
        return self.rig.max_watts or self.resolved_profile.get("max_watts") or 100.0

    @property
    def lowest_power_w(self) -> float:
        """The lowest power the radio's own setting is relied on for."""
        return self.resolved_profile.get("min_watts") or self.full_scale_w * LOWEST_SHARE

    @property
    def declared_power_w(self) -> float | None:
        """`[rig] power_w` held to the clamp: the power this station sets and declares."""
        if self.rig.power_w is None:
            return None
        return clamp_power(self.rig.power_w, self.rig.power_clamp_w, "")[0]

    @property
    def listens(self) -> bool:
        return any(p.listen for p in self.protocols.values() if p.enabled)


_PROTOCOL_HOSTS = {
    "pactor": ("ptc", "ptc-managed"),
    "vara": ("vara", "vara-managed"),
    "ardop": ("ardop", "ardop-managed"),
    "mercury": ("mercury",),
    "data2g": ("vara",),
    "aether": ("vara",),
    "ion": ("vara",),
    "ohf2800": ("vara",),
    "modem73": ("vara",),
    "sabir": ("hostapi",),
    "bateleur": ("bateleur", "s5066"),
    "ale": ("ale",),
    "selcall": ("selcall",),
    "dsc": ("dsc",),
    "flsu": ("flsu",),
    "hfdl": ("hfdl",),
    "air-selcal": ("air-selcal",),
    "sitor": ("sitor",),
    "rpr": ("kiss", "mail", "tracker", "tracker-managed", "agwpe"),
    "packet": ("kiss", "mail", "tracker", "tracker-managed", "agwpe"),
}


def load(path: str | Path, *, rig_name=None, environ=None) -> StationConfig:
    """Read and validate a station file. Every error names its key."""
    try:
        text = Path(path).read_text(encoding="utf-8")
    except FileNotFoundError:
        raise FileNotFoundError(f"There is no station file at {path}. Run hfmodem console setup to make one.") from None
    cfg = parse(tomllib.loads(text), rig_name=rig_name, environ=environ)
    account = cfg.mail.internet
    if account and account.password_file:
        file = Path(path).resolve().parent / Path(account.password_file).expanduser()
        cfg = replace(cfg, mail=replace(cfg.mail, internet=replace(account, password_file=str(file))))
    return cfg


def add_answer_width(parser):
    parser.add_argument('--answer-bw', type=int, choices=ANSWER_WIDTHS, metavar='HZ',
                        help='widest connected answer in Hz, including upgrades. Choose '
                             + ', '.join(map(str, ANSWER_WIDTHS)) + '. Overrides [listener] answer_bw.')


def add_recognition(parser, *, upgrade=True) -> None:
    """`--recognize` and `--upgrade`, which `with_recognition` puts over the station file's."""
    parser.add_argument("--recognize", action=BooleanOptionalAction, default=None,
                        help="know other hfmodem stations by a mark on connect bursts and by probes, or not, "
                             "for this run (default: [station] recognize, off)")
    parser.add_argument("--wide", action=BooleanOptionalAction, default=None,
                        help="allow wide Burst data with another consenting station (needs --recognize)")
    if upgrade:
        parser.add_argument("--upgrade", action=BooleanOptionalAction, default=None,
                            help="change to a better modem with a station known to run hfmodem, or not, "
                                 "for this run (default: [station] upgrade, off)")


def with_recognition(cfg: StationConfig, args) -> StationConfig:
    named = {name: value for name in ("recognize", "upgrade")
             if (value := getattr(args, name, None)) is not None}
    if (wide := getattr(args, 'wide', None)) is not None:
        ardop = replace(cfg.protocols.get('ardop', ProtocolConfig()), wide=wide)
        cfg = replace(cfg, protocols={**cfg.protocols, 'ardop': ardop})
    return replace(cfg, station=replace(cfg.station, **named)) if named else cfg


def ptt_line(environ=None) -> str:
    """The station's PTT output line, defaulting to RTS without a station file. Reads that
    one setting, so a tool runs on a file that holds a rig table alone."""
    path = (os.environ if environ is None else environ).get(STATION_ENV)
    try:
        raw = tomllib.loads(Path(path).read_text(encoding="utf-8")) if path else {}
    except FileNotFoundError:
        return "rts"
    return raw.get("rig", {}).get("ptt", {}).get("line", "rts")


def _cat_lines(rig, cat_port, keyed=None):
    """The CAT port's lines that are held at a level, as {line: high}. One that keys the radio is held low;
    `keyed` is the one that Hamlib keys there."""
    lines = {}
    for line in ("rts", "dtr"):
        level = getattr(rig, "cat_" + line)
        choice(level, ("", "high", "low"), "[rig]", "cat_" + line)
        if level:
            lines[line] = level == "high"
    if lines and rig.cat not in ("yaesu", "rigctld", "civ"):
        raise ConfigError(f'[rig] cat_rts and cat_dtr are not for cat = "{rig.cat}"')
    shared = cat_port not in (None, "", os.devnull) and rig.ptt.port and same_port(cat_port, rig.ptt.port)
    if line := rig.ptt.line if rig.ptt.backend == "rts" and shared else keyed:
        if lines.get(line):
            raise ConfigError(f'[rig] cat_{line} = "high" would key the radio: [rig.ptt] keys it with '
                              f'{line.upper()} on the same port')
        lines[line] = False
    return lines


def line_conf(line=None, lines=()):
    """Hamlib's settings for a radio keyed by `line` of its own CAT port, or by command where
    it is None, with the other lines of that port held at `lines`."""
    held = {name: high for name, high in dict(lines).items() if name.upper() != line}
    conf = [f'ptt_type={line}'] if line else []
    if line == 'RTS' or 'rts' in held:
        # Under hardware handshake, many radios' default, the serial driver raises RTS itself
        # and Hamlib refuses to set it.
        conf.append('serial_handshake=None')
    return ','.join(conf + [f"{name}_state={'ON' if high else 'OFF'}" for name, high in held.items()])


def cat_line_argv(profile=None, *, environ=None):
    """The Hamlib option that holds the CAT port's lines where the station file says; a quiet
    session holds both low. [] leaves them as the port opens."""
    if quiet.on():
        lines = dict(rts=False, dtr=False)
    elif profile is not None:
        lines = profile.get("cat_lines", {})
    else:
        env = os.environ if environ is None else environ
        path = env.get(STATION_ENV)
        raw = tomllib.loads(Path(path).read_text(encoding="utf-8")) if path and Path(path).is_file() else {}
        # A file with no schema holds a rig table alone, for the capture and cleanup tools.
        lines = parse(raw, environ=env).resolved_profile.get("cat_lines", {}) if "schema" in raw else {}
    if not lines:
        return []
    return ["--set-conf=" + line_conf(lines=lines)]


def mail_station() -> Station:
    path = os.environ.get(STATION_ENV)
    return load(path).station if path else Station()


def mail_reminder_s(station=None) -> float:
    station = station or mail_station()
    return station.id_interval_s if station.id_reminder else 0.


def station_profile() -> Profile | None:
    """The emission profile this station selected, or None when no station file is named.

    For the tools that key a transmitter and hold no station file of their own.
    None is not a default profile — it is the absence of a declaration, and a
    caller that has to assume something should assume the stricter thing.
    """
    path = os.environ.get(STATION_ENV)
    if not path:
        return None
    try:
        return load(path).profile
    except (OSError, ValueError) as exc:
        raise ConfigError(f"{STATION_ENV} names {path}: {exc}") from exc


def spell_power(watts: float) -> str:
    return f"{watts:.4g} W" if watts >= 1 else f"{watts * 1000:.3g} mW"


def clamp_power(watts: float, clamp_w: float | None, what: str, *,
                clamp="station clamp ([rig] power_clamp_w)") -> tuple[float, str]:
    """`watts` held to the station's power clamp, and the warning to show when that
    lowered it; an empty warning when it did not."""
    if clamp_w is None or watts <= clamp_w:
        return watts, ""
    held = spell_power(clamp_w)
    return clamp_w, f"warning: {what} asks {spell_power(watts)}, above the {held} {clamp}; setting {held}"


class PowerLimits(NamedTuple):
    full_scale_w: float
    clamp_w: float | None
    tune_w: float
    tune_carrier: bool


def power_limits() -> PowerLimits:
    """The named station file's RFPOWER full scale, power clamp and TUNE carrier, for
    tools that hold no station file of their own. No file: the selected rig's profile."""
    path = os.environ.get(STATION_ENV)
    if not path:
        from .rigs import RIGS, resolve_rig
        profile = RIGS[resolve_rig()]
        return PowerLimits(profile.get("max_watts") or 100.0, None, TUNE_POWER_W,
                           profile["tune_carrier"])
    try:
        cfg = load(path)
    except (OSError, ValueError) as exc:
        raise ConfigError(f"{STATION_ENV} names {path}: {exc}") from exc
    return PowerLimits(cfg.full_scale_w, cfg.rig.power_clamp_w, cfg.rig.tune_power_w,
                       cfg.resolved_profile.get("tune_carrier", True))


def tx_drive(override: float | None = None) -> float:
    """The command line, selected chain or volume-derived drive, in that order."""
    if override is not None:
        from .rigs import resolve_rig
        if resolve_rig() != "ft891":
            override = _unit_interval(override, "tx_drive")
        return override
    path = os.environ.get(STATION_ENV)
    if not path:
        from .rigs import resolve_rig
        if resolve_rig() != "ft891":
            warn_config("selected audio chain has no tx_drive; using provisional playback drive 0.6")
            return levels.TX_DRIVE
        return levels.TX_DRIVE
    try:
        return load(path).contact_drive()
    except (OSError, ConfigError) as exc:
        raise ConfigError(f"{STATION_ENV} names {path}: {exc}") from exc


#: A correction, not a clock. Past this the number is a misreading — the offset
#: the driver DOES report is 26 ms on this station's hardware, and a residual
#: several times that is a broken measurement being handed to the transmitter.
TX_LATENCY_RANGE_MS = (0.0, 60.0)


def tx_latency_ms(override: float | None = None) -> float:
    from .rigs import resolve_tx_timing

    return resolve_tx_timing(override).tx_latency_ms


def answer_cipher_modes(protocol: str) -> str:
    """`[protocols.<protocol>] answer_cipher_modes`, "none" when no station file is named."""
    path = os.environ.get(STATION_ENV)
    if not path:
        return "none"
    try:
        table = load(path).protocols.get(protocol)
    except (OSError, ValueError) as exc:
        raise ConfigError(f"{STATION_ENV} names {path}: {exc}") from exc
    return "none" if table is None else table.answer_cipher_modes


def regulatory(path: str | None = None) -> str:
    """`[station] regulatory` from the station file, or "" when none is named."""
    path = path or os.environ.get(STATION_ENV)
    if not path:
        return ""
    try:
        return load(path).station.regulatory
    except (OSError, ValueError) as exc:
        raise ConfigError(f"{STATION_ENV} names {path}: {exc}") from exc


def id_mode(path: str | None = None) -> str:
    """The station's closing ID preference. Standalone calls without a file use Morse."""
    path = path or os.environ.get(STATION_ENV)
    if not path:
        return "cw"
    try:
        return load(path).station.id_mode
    except (OSError, ValueError) as exc:
        raise ConfigError(f"{STATION_ENV} names {path}: {exc}") from exc


def client_sid(override: str = "", path: str | None = None) -> str:
    """What this run announces itself as to a Winlink gateway: the flag if one
    was given, else the station file's `[station] client_sid`, else ours.

    A gateway may refuse a client type it does not know, and that refusal ends
    the session before any mail can move. What a station announces is a claim
    the operator makes about their own station, so it is the operator's to set
    and this project ships only its own honest name. `path` names the station
    file when it is not the one in the environment.
    """
    if override:
        return _check_client_sid(override, "--mail-sid")
    path = path or os.environ.get(STATION_ENV)
    if not path:
        return CLIENT_SID
    try:
        return load(path).station.client_sid
    except (OSError, ConfigError) as exc:
        raise ConfigError(f"{STATION_ENV} names {path}: {exc}") from exc


def table_bank(override: str | None = None, path: str | None = None,
               cfg: StationConfig | None = None) -> Path | None:
    """The table bank directory: the flag if one was given, else the station
    file at ``path``'s `[protocols.vara] table_bank`, relative to that file.
    None means the built-in tables, as does an empty value. `cfg` is that file,
    already loaded. Without ``path`` no station file is read, so a tool that
    never read one does not start depending on it."""
    if override is not None:
        return Path(override).expanduser().absolute() if override else None
    if not path:
        return None
    if cfg is None:
        try:
            cfg = load(path)
        except (OSError, ValueError) as exc:
            raise ConfigError(f"station file {path}: {exc}") from exc
    vara = cfg.protocols.get('vara')
    if vara is None or not vara.table_bank:
        return None
    return Path(path).expanduser().absolute().parent / Path(vara.table_bank).expanduser()


def peer_table_bank(peer: str, path: str | None, cfg: StationConfig | None = None) -> tuple[str, Path | None] | None:
    """The station file's `[protocols.vara.table_banks]` entry for an outbound
    link to ``peer``, as ``(entry, directory)``: the entry with the peer's SSID
    over the one without, and ``None`` as the directory for ``""``, the
    built-in tables. None when no entry names the peer."""
    if not path:
        return None
    if cfg is None:
        try:
            cfg = load(path)
        except (OSError, ValueError) as exc:
            raise ConfigError(f"station file {path}: {exc}") from exc
    vara = cfg.protocols.get('vara')
    entries = {call.upper(): bank for call, bank in (vara.table_banks if vara else {}).items()}
    peer = peer.upper()
    entry = next((call for call in (peer, peer.split('-')[0]) if call in entries), None)
    if entry is None:
        return None
    bank = entries[entry]
    return entry, Path(path).expanduser().absolute().parent / Path(bank).expanduser() if bank else None


def password_file() -> str:
    """The password file this station keeps, or "" where it keeps none."""
    return os.environ.get("WINLINK_PASSWORD_FILE") or (str(PASSWORD_FILE) if PASSWORD_FILE.is_file() else "")


def mail_password(flag: str = "", path: str = "") -> str:
    """The answer to a gateway's ;PQ: challenge, from somewhere that is not argv.

    A password spelled out as a flag argument has two ways out and takes both.
    It is in the process's argv, which every `ps` on the machine can read for
    the life of the run; and it is copied by anything that echoes a command
    line, which is how `tools/onair.sh` came to write its own `ps -o command=`
    into the rig claim and print it back at the next launcher that asked.

    So a file whose mode is the operator's business, or the environment, and the
    flag last and loudly. Two explicit sources are refused rather than ranked:
    at a rig, a setting that silently did not apply is the whole failure mode
    this file's unknown-key rule exists for.
    """
    if flag and path:
        raise ConfigError(
            "`--mail-password` and `--mail-password-file` both name a password; "
            "give one.")
    if path:
        p = Path(path).expanduser()
        try:
            mode = p.stat().st_mode
        except OSError as exc:
            raise ConfigError(f"--mail-password-file names {p}: {exc}") from exc
        if mode & 0o077:
            print(f"!! {p} is readable beyond its owner — chmod 600 it",
                  file=sys.stderr)
        return p.read_text(encoding="utf-8").strip()
    if flag:
        print("!! `--mail-password` puts the password in this process's argv, where "
              f"every `ps` on this machine can read it and every `tee` writes it "
              f"down. Export {PASSWORD_ENV}, or pass --mail-password-file.",
              file=sys.stderr)
    return flag or os.environ.get(PASSWORD_ENV, "")


def _station_field(name: str, what: str, hint: str, path: str | None) -> str:
    path = path or os.environ.get(STATION_ENV)
    found = ""
    if path:
        try:
            found = getattr(load(path).station, name)
        except (OSError, ValueError) as exc:
            warn_config(f"{STATION_ENV} names {path}: {exc}")
    if not found:
        warn_config(f"no {what} configured: {hint} in the file {STATION_ENV} names")
    return found


def mycall(path: str | None = None) -> str:
    """The callsign a tool signs with: `$MYCALL`, else `[station] mycall`.

    Empty, with a warning, when neither names one; a tool carries on without it.
    `path` names the station file when it is not the one in the environment.
    """
    return os.environ.get("MYCALL") or _station_field(
        "mycall", "callsign", "export MYCALL, or set [station] mycall", path)


def grid(path: str | None = None) -> str:
    """`[station] grid`, for the B2F comment line and for tools that place the station.

    Pat writes `; TARGET DE MYCALL (LOCATOR)` and so does every other B2F client
    a gateway sees; a station that declared its grid should say it. Empty, with a
    warning, when none is declared.
    """
    return _station_field("grid", "grid", "set [station] grid", path)


def _check_client_sid(value: str, where: str) -> str:
    # A CR here would not be a malformed SID; it would be a second protocol line
    # of the setter's choosing, injected into the handshake.
    # A leading '-' would be read as an option by every command line it rides.
    if (not value or value.startswith("-")
            or any(c < " " or c > "~" or c in "[]$" for c in value)):
        raise ConfigError(
            f"{where}: client_sid is the NAME and VERSION only, as in "
            f"{CLIENT_SID!r} — printable ASCII, no brackets, no '$' and no leading '-'. "
            "hfmodem writes the brackets and appends the B2F capability "
            "letters itself, because those state what this code can do and "
            "are not an identity to choose.")
    return value


def _listener_table(raw):
    """The [listener] table, with an earlier `mail_ssid` read as the service table it became."""
    table = dict(raw)
    if "mail_ssid" in table:
        call = table.pop("mail_ssid")
        if not isinstance(call, str) or not re.fullmatch(r"[A-Za-z0-9/-]*", call):
            raise ConfigError('[listener] mail_ssid is no longer used; write [listener.services] 10 = "mail"')
        ssid = re.search(r"-0*([1-9][0-9]?|[A-Z])$", call.upper())
        if ssid:
            table.setdefault("services", {ssid[1]: "mail"})
        warn_config('[listener] mail_ssid still works, but write this instead: '
                    f'[listener.services] {ssid[1] if ssid else 10} = "mail"')
    return table


def warn_config(message):
    print(f"warning: {message}", file=sys.stderr)


@cache
def _warn_program(tables):
    warn_config(f"{tables} program is no longer used. The built-in modem runs.")


@cache
def warn_unlimited(because):
    """Said where the profile is applied, once: a console reads its station file several times."""
    warn_config(f"{because}; no emission limits applied")


def _unit_interval(value, key):
    if (isinstance(value, bool) or not isinstance(value, (int, float))
            or not math.isfinite(value) or not 0 <= value <= 1):
        warn_config(f"{key} must be finite and between 0 and 1; using provisional 0.6")
        return levels.TX_DRIVE
    return value


def _audio_policy(table):
    from .audio_policy import StreamPolicy, validate_buffer
    try:
        StreamPolicy(table.get("wasapi_mode", "exclusive"),
                     table.get("wasapi_auto_convert", False))
        if sys.platform == "win32":
            validate_buffer(table.get("blocksize", 128), table.get("latency", "low"))
    except ValueError as exc:
        raise ConfigError(f"[audio] {exc}") from exc


def _chain_audio(raw: dict, common: dict, chain: str, *, device_default="") -> ChainAudio:
    table = {key: common[key] for key in ("rate", "blocksize", "latency", "capture_dir",
                                                       "wasapi_mode", "wasapi_auto_convert")
             if key in common}
    table.update(raw)
    _audio_policy(table)
    defaults = ChainAudio(input=device_default, output=device_default)
    def discard(key, reason):
        warn_config(f"[audio.chains.{chain}]: {key} {reason}; using provisional default")
        table.pop(key, None)
    for key, value in list(table.items()):
        if key not in ChainAudio.__dataclass_fields__:
            discard(key, "is unknown")
        elif key == "p4_answer_residual_ms":
            if (type(value) not in (int, float) or not math.isfinite(value)
                    or not -60 <= value <= 60):
                raise ConfigError("p4_answer_residual_ms must be finite in [-60, 60] ms")
        elif key == "gain_range":
            if (not isinstance(value, list) or len(value) != 2
                    or any(type(v) not in (int, float) or not math.isfinite(v) for v in value)
                    or not 0 <= value[0] <= value[1] <= 1):
                discard(key, "must be two finite bounds in [0, 1]")
            else:
                table[key] = tuple(value)
        elif key in ("input_gain", "tx_drive", "p1_drive", "p3_drive", "p4_drive",
                     "codec_output", "rx_floor_dbfs", "tx_latency_ms", "rx_hot_rms", "rx_silent_rms",
                     "peak_limit_dbfs", "peak_target_dbfs"):
            valid = type(value) in (int, float) and math.isfinite(value)
            if key.endswith("drive") or key == "input_gain":
                valid = valid and 0 <= value <= 1
            elif key == "tx_latency_ms":
                valid = valid and 0 <= value <= 60
            elif key.endswith("dbfs"):
                valid = valid and value < 0
            else:
                valid = valid and 0 < value <= 1
            if not valid:
                discard(key, "has an invalid range or non-finite value")
        elif key in ("wasapi_mode", "wasapi_auto_convert") or (
                key == "blocksize" and sys.platform == "win32"):
            pass        # settled by _audio_policy above; 0 is host-selected on WASAPI
        elif key in ("rate", "blocksize"):
            if type(value) is not int or value <= 0:
                discard(key, "must be a positive integer")
        elif key == "latency":
            if value not in ("low", "high"):
                discard(key, "must be low or high")
        elif key == "calibration_status":
            if value not in ("UNMEASURED", "PROVISIONAL", "INFERRED", "MEASURED"):
                discard(key, "is unknown")
        elif not isinstance(value, str):
            discard(key, "must be a string")
    if table.get("gain_range") and table.get("input_gain") is not None:
        lo, hi = table["gain_range"]
        if not lo <= table["input_gain"] <= hi:
            warn_config(f"[audio.chains.{chain}]: input_gain outside gain_range; retaining operator value")
    if table.get("calibration_status") == "MEASURED" and not table.get("calibration_evidence"):
        warn_config(f"[audio.chains.{chain}]: MEASURED requires calibration_evidence; treating as PROVISIONAL")
        table["calibration_status"] = "PROVISIONAL"
    for lo, hi in (("rx_silent_rms", "rx_hot_rms"), ("peak_target_dbfs", "peak_limit_dbfs")):
        if table.get(lo, getattr(defaults, lo)) >= table.get(hi, getattr(defaults, hi)):
            discard(lo, "conflicts with " + hi)
            discard(hi, "conflicts with " + lo)
    for key in ("input", "output"):
        if not table.get(key):
            table[key] = device_default
    if table.get("p4_answer_residual_ms") and not table.get("p4_answer_residual_evidence", "").strip():
        raise ConfigError("p4_answer_residual_ms requires p4_answer_residual_evidence")
    return ChainAudio(**table)


def _optional_tables(raw, known, where):
    if not isinstance(raw, dict):
        warn_config(f"{where}: expected tables; ignored")
        return {}
    tables = {}
    for key, table in raw.items():
        if key not in known or not isinstance(table, dict):
            warn_config(f"{where}.{key}: unknown or invalid table; ignored")
        else:
            tables[key] = dict(table)
    return tables


def parse(raw: dict, *, rig_name=None, environ=None) -> StationConfig:
    from .rigs import RIGS, profile_cat, resolve_profile
    environ = os.environ if environ is None else environ
    if raw.get("schema") != SCHEMA:
        raise ConfigError(f"schema must be {SCHEMA} (got {raw.get('schema')!r})")
    body = {k: v for k, v in raw.items() if k != "schema"}
    unknown = sorted(set(body) - {"station", "rig", "audio", "protocols", "logging", "voice", "models", "desk", "bbs", "recording", "beacon", "listener", "mail", "held_mail", "freedv_reporter", "hamdv", "pskreporter", "wsprnet", "ohfd_org", "rbn", "aprs", "wmhi"})
    if unknown:
        raise ConfigError(f"unknown top-level table(s) {', '.join(unknown)}")

    st_raw = dict(body.get("station", {}))
    settings = {k: st_raw.pop(k) for k in ("licence", "because") if k in st_raw}
    station = build_section(Station, st_raw, "[station]", regulatory_settings=settings)

    if "dial_hz" in body.get("rig", {}):
        raise ConfigError(
            "[rig]: write centre_hz, not dial_hz. A gateway list publishes the "
            "channel CENTRE and the dial is derived as centre − "
            f"{band.DIAL_OFFSET_HZ} Hz.")
    rig_raw = dict(body.get("rig", {}))
    profiles = _optional_tables(rig_raw.pop("profiles", {}), RIGS, "[rig.profiles]")
    legacy_model = rig_raw.get("model") or None
    ptt_raw = dict(rig_raw.pop("ptt", {}))
    name, selected, sources = resolve_profile(rig_name, environ=environ,
                                              legacy_model=legacy_model, profiles=profiles,
                                              station_ptt_port=ptt_raw.get("port"))
    rig_source = ("operator-flag" if rig_name else "HFMODEM_RIG" if environ.get("HFMODEM_RIG")
                  else "[rig] model" if legacy_model else "default")
    rig_raw["model"] = name
    if "line" in ptt_raw:
        sources["ptt_line"] = "station-toml"
    rig_raw.setdefault("cat", profile_cat(name))
    # The model token also matches Hamlib identities that omit the manufacturer.
    rig_raw.setdefault("identity", selected.get("identity", "" if name == "generic" else name))
    keyed = None
    if name == "generic":
        if rig_raw["cat"] not in ("rigctld", "none") and not selected.get("model"):
            raise ConfigError("[rig.profiles.generic] model must be a positive Hamlib model number")
        ptt_raw.setdefault("backend", "rts" if "line" in ptt_raw else "cat")
        line = str(ptt_raw.get("line", "rts")).upper()
        cat_port, ptt_port = selected.get("cat_port"), selected.get("ptt_port")
        shared = bool(ptt_raw["backend"] == "rts" and cat_port and ptt_port and same_port(cat_port, ptt_port))
        if shared:
            # rigctld holds the CAT port, so Hamlib keys the line there and hfmodem keys Hamlib.
            if rig_raw["cat"] != "rigctld":
                raise ConfigError('[rig.ptt] on the CAT port needs [rig] cat = "rigctld"')
            keyed = line.lower()
            ptt_raw["backend"], ptt_raw["port"] = "cat", ""
            selected.pop("ptt_port")
        selected["ptt_backend"] = ptt_raw["backend"]
        selected["ptt_type"] = (line if shared or ptt_raw["backend"] == "rts" else
                                "RIG" if ptt_raw["backend"] == "cat" else "VOX")
        selected["mode"] = rig_raw.setdefault("mode", selected["mode"])
        settle = ptt_raw.setdefault("settle_s", selected["settle"])
        if type(settle) in (int, float) and settle > MAX_SETTLE_S:
            raise ConfigError(f"[rig.ptt] settle_s = {settle:g} is in seconds, and at most {MAX_SETTLE_S:g}: "
                              f"for {settle:g} ms write settle_s = {settle / 1000:g}")
        if type(settle) in (int, float):
            if not settle > 0:
                raise ConfigError(f"[rig.ptt] settle_s = {settle:g} gives the radio no time to switch: write the seconds "
                                  "from key-down to audio, such as 0.035")
            selected["settle"] = settle
    elif name == "ft891":
        if "settle" in profiles.get("ft891", {}):
            ptt_raw["settle_s"] = selected["settle"]
    else:
        rig_raw["mode"] = selected["mode"]
        ptt_raw["settle_s"] = selected["settle"]
        if "ptt_backend" in selected:
            ptt_raw["backend"] = selected["ptt_backend"]
    ptt_raw["port"] = "" if ptt_raw.get("backend") == "vox" else selected.get("ptt_port", "")
    ptt = build_section(Ptt, ptt_raw, "[rig.ptt]")
    if "filter_hz" in rig_raw:
        lo_hi = rig_raw["filter_hz"]
        if not (isinstance(lo_hi, list) and len(lo_hi) == 2
                and all(isinstance(v, int) for v in lo_hi) and 0 <= lo_hi[0] < lo_hi[1]):
            raise ConfigError("[rig]: filter_hz is [lo, hi] in whole Hz, lo below hi")
        rig_raw["filter_hz"] = tuple(lo_hi)
    rig = build_section(Rig, rig_raw, "[rig]", ptt=ptt)
    theirs = hamlib.address(rig.host, rig.port)
    rig = replace(rig, port=hamlib.rigctld_port(rig=rig, environ=environ))
    if name == "generic" and rig.cat == "none":
        # A flight serves the dial that was set by hand from a rigctld with no radio.
        selected.update(model=hamlib.NET_RIGCTL, cat_port=hamlib.address("127.0.0.1", rig.port))
    elif hamlib.relayed(rig_raw, selected):
        # hfmodem keys the radio, so it needs a rigctld that does not. It runs its own,
        # which controls the radio through theirs.
        if rig.port == rig_raw.get("port", hamlib.RIGCTLD_PORT):
            rig = replace(rig, port=hamlib.RIGCTLD_PORT + (rig.port == hamlib.RIGCTLD_PORT))
        rig = replace(rig, host="127.0.0.1")
        selected.update(radio_model=selected["model"], model=hamlib.NET_RIGCTL, cat_port=theirs)
    if lines := _cat_lines(rig, selected.get("cat_port"), keyed):
        selected["cat_lines"] = lines
        for line, high in lines.items():
            selected["cat_" + line], sources["cat_" + line] = high, "station-toml"
    audio_raw = dict(body.get("audio", {}))
    known_chains = {r.get("audio_chain") for r in RIGS.values()} - {None}
    chains = _optional_tables(audio_raw.pop("chains", {}), known_chains, "[audio.chains]")
    settings = audio_raw if name == "ft891" else dict(chains.get(selected["audio_chain"], {}))
    measured = {key: settings.pop(key) for key in TxLevel.__dataclass_fields__ if key in settings}
    low_power = settings.pop("low_power", [])
    if not isinstance(low_power, list) or not all(isinstance(row, dict) for row in low_power):
        raise ConfigError("low_power must be a list of tables, as `rig drive --low-power` writes it")
    if "tx_drive" in settings:
        sources["tx_drive"] = "station-toml"
    tx_level = None
    if measured:
        if not {"tx_level_dbfs", "tx_level_power_w"} <= measured.keys():
            raise ConfigError("tx_level_dbfs and tx_level_power_w belong together")
        tx_level = build_section(TxLevel, measured, "[audio] transmit level")
    if name == "ft891":
        optional_keys = ("gain_range", "rx_floor_dbfs", "p1_drive", "p3_drive",
                         "p4_drive", "calibration_status", "calibration_evidence")
        calibration = {key: audio_raw.pop(key) for key in optional_keys if key in audio_raw}
        if calibration:
            checked = _chain_audio(calibration, {}, "ft891_external")
            calibration = {key: getattr(checked, key) for key in calibration}
        _audio_policy(audio_raw)
        audio = build_section(Audio, audio_raw, "[audio]")
        chain = "ft891_external"
    else:
        calibration = {}
        # Check flat spelling without constructing the mobile Audio defaults.
        unknown = set(audio_raw) - set(Audio.__dataclass_fields__)
        if unknown:
            warn_config(f"[audio]: unknown key(s) {', '.join(sorted(unknown))}; ignored")
        chain = selected["audio_chain"]
        audio = _chain_audio(settings, audio_raw, chain,
                             device_default=selected.get("audio_device", ""))

    from .audio_endpoints import EndpointError, decode_selector
    for key, direction in (("input", "in"), ("output", "out")):
        value = getattr(audio, key)
        if isinstance(value, str) and value.startswith("wasapi:"):
            try:
                selector = decode_selector(value)
            except EndpointError as exc:
                raise ConfigError(f"[audio] {key}: {exc}") from exc
            if selector["direction"] != direction:
                raise ConfigError(f"[audio] {key}: endpoint direction must be {direction}")
            if audio.rate != 48000:
                raise ConfigError("[audio] WASAPI station rate must be 48000 Hz; "
                                  "set Windows Sound properties to the same rate")

    protocols = {}
    selected_name = name
    dropped = []
    for name, table in body.get("protocols", {}).items():
        if name not in _PROTOCOL_HOSTS:
            raise ConfigError(
                f"[protocols.{name}]: unknown protocol. "
                f"Known: {', '.join(sorted(_PROTOCOL_HOSTS))}")
        table = dict(table)
        if name in ("mercury", "data2g") and table.pop("program", None):
            dropped.append(f"[protocols.{name}]")
        p = build_section(ProtocolConfig, table, f"[protocols.{name}]")
        if isinstance(p.pty, str) and p.pty:
            p = replace(p, pty=os.path.expanduser(p.pty))
        if not isinstance(p.bbs_directory, str) or '\x00' in p.bbs_directory:
            raise ConfigError(f'[protocols.{name}]: bbs_directory must be a path string without NUL')
        if p.bbs_directory and name != 'vara':
            raise ConfigError(f'[protocols.{name}]: bbs_directory is only supported for vara')
        if not isinstance(p.table_bank, str) or '\x00' in p.table_bank:
            raise ConfigError(f'[protocols.{name}]: table_bank must be a path string without NUL')
        if p.table_bank and name != 'vara':
            raise ConfigError(f'[protocols.{name}]: table_bank is only supported for vara')
        if p.table_banks and name != 'vara':
            raise ConfigError(f'[protocols.{name}]: table_banks is only supported for vara')
        if not isinstance(p.table_banks, dict):
            raise ConfigError(f'[protocols.{name}.table_banks]: expected a table of callsigns')
        if len({call.upper() for call in p.table_banks}) != len(p.table_banks):
            raise ConfigError(f'[protocols.{name}.table_banks]: two entries name one callsign')
        for call, bank in p.table_banks.items():
            if not _PEER_CALL.fullmatch(call):
                raise ConfigError(f'[protocols.{name}.table_banks]: {call!r} is not a callsign')
            if not isinstance(bank, str) or '\x00' in bank:
                raise ConfigError(f'[protocols.{name}.table_banks] {call}: must be a path string without NUL')
        if p.wmhi_port:
            if name not in WMHI_PROTOCOLS:
                raise ConfigError(f'[protocols.{name}]: wmhi_port is only supported for '
                                  + ', '.join(WMHI_PROTOCOLS))
            if type(p.wmhi_port) is not int or not 1 <= p.wmhi_port <= 65534:
                raise ConfigError(f'[protocols.{name}]: wmhi_port must be 1 to 65534, or 0 for none')
            if p.enabled and (not p.host or p.host.endswith('-managed')):
                raise ConfigError(f'[protocols.{name}]: wmhi_port needs a host that is not managed')
        if 'high_speed' in table and (name != 'vara' or type(p.high_speed) is not bool):
            raise ConfigError(f'[protocols.{name}]: high_speed is a true/false setting for vara only')
        if 'answer_cipher_modes' in table:
            if name not in ANSWER_CIPHER_MODES:
                raise ConfigError(f'[protocols.{name}]: answer_cipher_modes is only supported for '
                                  'vara, pactor and ardop')
            choice(p.answer_cipher_modes, ANSWER_CIPHER_MODES[name], f'[protocols.{name}]',
                   'answer_cipher_modes')
        if 'wide' in table and (name != 'ardop' or type(p.wide) is not bool):
            raise ConfigError(f'[protocols.{name}]: wide is a true/false setting for ardop only')
        if name == 'modem73' and str(p.bandwidth) not in ('', '2400'):
            raise ConfigError('[protocols.modem73] bandwidth must be 2400')
        if name == 'ohf2800' and str(p.bandwidth) not in ('', '500', '2800'):
            raise ConfigError('[protocols.ohf2800] bandwidth must be 500 or 2800')
        if name == 'ardop' and p.bandwidth != '':
            token = p.arqbw
            if not re.fullmatch(r'(?:200|500|1000|2000)(?:MAX|FORCED)|2400MAX', token):
                raise ConfigError('[protocols.ardop] invalid bandwidth')
            if token == '2400MAX' and isinstance(p.options, dict) and not p.options.get('burst', True):
                raise ConfigError('[protocols.ardop] 2400 Hz needs Burst')
            p = replace(p, bandwidth=str(p.bandwidth).upper())
        if p.enabled:
            choice(p.host, _PROTOCOL_HOSTS[name], f"[protocols.{name}]", "host")
            if p.host.endswith('-managed') and not p.auth_token_file:
                raise ConfigError(f'[protocols.{name}]: managed host requires auth_token_file')
            if p.auth_token_file and not p.host.endswith('-managed'):
                raise ConfigError(f'[protocols.{name}]: auth_token_file requires a managed host')
            if p.host.endswith('-managed') and (p.cmd_port or p.data_port):
                raise ConfigError(f'[protocols.{name}]: managed host uses port, not cmd_port/data_port')
            if p.host.endswith('-managed') and p.pty:
                raise ConfigError(f'[protocols.{name}]: managed host cannot expose a pty')
        if name in PROTOCOL_VALIDATORS:
            PROTOCOL_VALIDATORS[name](p, f"[protocols.{name}]", frozenset(table))
        protocols[name] = p
    if dropped:
        _warn_program(" and ".join(dropped))

    voice_raw = dict(body.get("voice", {}))
    if "exchange" in voice_raw:
        voice_raw["exchange"] = tuple(voice_raw["exchange"])
    voice = build_section(Voice, voice_raw, "[voice]")
    models = build_section(Models, dict(body.get("models", {})), "[models]")
    mail = dict(body.get("mail", {}))
    if "lx" in mail:
        if not isinstance(mail["lx"], dict):
            raise ConfigError('[mail.lx] must be a table')
        mail["lx"] = build_section(Reticulum, mail["lx"], "[mail.lx]")
    if "internet" in mail:
        if not isinstance(mail["internet"], dict):
            raise ConfigError('[mail.internet] must be a table')
        mail["internet"] = build_section(InternetMail, mail["internet"], "[mail.internet]")
    cfg = StationConfig(station, rig, audio, protocols, selected_name, rig_source, chain,
                        selected, sources, calibration, voice, models,
                        build_section(Desk, dict(body.get("desk", {})), "[desk]"),
                        build_section(BBSReference, dict(body.get("bbs", {})), "[bbs]"),
                        build_section(Recording, dict(body.get("recording", {})), "[recording]"),
                        build_section(Beacon, dict(body.get("beacon", {})), "[beacon]"),
                        build_section(Listener, _listener_table(body.get("listener", {})), "[listener]"),
                        build_section(Mail, mail, "[mail]"),
                        build_section(HeldMail, dict(body.get("held_mail", {})), "[held_mail]"),
                        build_section(FreeDVReporter, dict(body.get("freedv_reporter", {})), "[freedv_reporter]"),
                        build_section(HamDV, dict(body.get("hamdv", {})), "[hamdv]"),
                        build_section(PSKReporter, dict(body.get("pskreporter", {})), "[pskreporter]"),
                        build_section(WSPRnet, dict(body.get("wsprnet", {})), "[wsprnet]"),
                        build_section(OhfdOrg, dict(body.get("ohfd_org", {})), "[ohfd_org]"),
                        build_section(RBN, dict(body.get("rbn", {})), "[rbn]"),
                        build_section(Aprs, dict(body.get("aprs", {})), "[aprs]"),
                        _wmhi(body.get("wmhi", {})), tx_level,
                        tuple(build_section(LowPower, row, "low_power") for row in low_power))
    _validate(cfg)
    cfg = clamp_key_limits(cfg)
    floor = selected.get("min_watts")
    if cfg.rig.power_clamp_w is not None and floor and cfg.rig.power_clamp_w < floor:
        warn_config(f"[rig] power_clamp_w {cfg.rig.power_clamp_w:g} W is below the "
                    f"{cfg.selected_rig.upper()}'s {floor:g} W minimum; clamping at {floor:g} W")
        cfg = replace(cfg, rig=replace(cfg.rig, power_clamp_w=float(floor)))
    return cfg


def _wmhi(table):
    table = dict(table)
    if isinstance(table.get("modes"), list):
        table["modes"] = tuple(table["modes"])
    return build_section(Wmhi, table, "[wmhi]")


def clamp_key_limits(cfg, *, ceiling_s=None, source=None):
    from .rigs import clamp_key_limit
    limits = {key: clamp_key_limit(getattr(cfg.rig, key), profile=cfg.resolved_profile,
                                  name=cfg.selected_rig, setting=f"[rig] {key}",
                                  ceiling_s=ceiling_s, source=source)
              for key in ("max_key_s", "voice_max_key_s", "tune_max_key_s")}
    return replace(cfg, rig=replace(cfg.rig, **limits))


def _validate(cfg: StationConfig) -> None:
    st, audio, rig = cfg.station, cfg.audio, cfg.rig
    check_station_rig(st, rig)
    if rig.max_key_s > LONG_KEY_S:
        warn_config(f"[rig] max_key_s = {rig.max_key_s:g} is in seconds: a stuck transmitter would stay on for "
                    f"{rig.max_key_s / 60:.0f} minutes")
    for name, most in (("latitude", 90), ("longitude", 180)):
        value = getattr(st, name)
        if value is not None and (type(value) not in (int, float) or not -most <= value <= most):
            raise ConfigError(f"[station]: {name} must be degrees from -{most} to {most}")
    if (st.latitude is None) != (st.longitude is None):
        raise ConfigError("[station]: latitude and longitude go together")
    if not isinstance(st.mail_dir, str) or "\x00" in st.mail_dir:
        raise ConfigError("[station]: mail_dir must be a path string without NUL characters")
    if st.mail_system != "":
        choice(st.mail_system, tuple(MAIL_SYSTEMS), "[station]", "mail_system")
    if not isinstance(cfg.desk.adif_dir, str) or "\x00" in cfg.desk.adif_dir:
        raise ConfigError("[desk]: adif_dir must be a path string without NUL characters")
    if cfg.desk.lan_address != "":
        try:
            address = ipaddress.IPv4Address(str(cfg.desk.lan_address))
        except ValueError:
            raise ConfigError("[desk]: lan_address must be an IPv4 address") from None
        if not address.is_private or address.is_unspecified or address.is_loopback:
            raise ConfigError("[desk]: lan_address must be this computer's address on a home network")

    for name, value in (("models.memory_gb", cfg.models.memory_gb),
                        ("voice.speed", cfg.voice.speed), ("voice.silence_s", cfg.voice.silence_s),
                        ("voice.max_over_s", cfg.voice.max_over_s)):
        if not isinstance(value, (float, int)) or not math.isfinite(value) or value <= 0:
            raise ConfigError(f"{name} must be finite and positive")
    for name, value in (("drive", 0. if cfg.voice.drive is None else cfg.voice.drive),
                        ("vad_threshold", cfg.voice.vad_threshold)):
        if not isinstance(value, (int, float)) or not math.isfinite(value) or not 0 <= value <= 1:
            raise ConfigError(f"voice.{name} must be finite and between 0 and 1")
    if not isinstance(cfg.voice.preroll_s, (float, int)) or not math.isfinite(cfg.voice.preroll_s) or not 0 <= cfg.voice.preroll_s <= 2:
        raise ConfigError("voice.preroll_s must be between 0 and 2 seconds")
    choice(cfg.voice.id_mode, ("voice",), "[voice]", "id_mode")
    choice(cfg.voice.compression, ("off", "soft", "medium", "strong"), "[voice]", "compression")
    choice(cfg.voice.phonetics, ("nato", "alternate", "varied"), "[voice]", "phonetics")
    choice(cfg.voice.synthesis_backend, ("kokoro", "piper"), "[voice]", "synthesis_backend")
    if not isinstance(cfg.voice.synthesis_speaker, int) or cfg.voice.synthesis_speaker < 0:
        raise ConfigError("voice.synthesis_speaker must be a nonnegative speaker ID")
    if any(field not in ("report", "location", "name") for field in cfg.voice.exchange):
        raise ConfigError("[voice] exchange fields: report, location, name")
    if not isinstance(cfg.voice.voice_agc, int) or cfg.voice.voice_agc not in (1, 2, 3, 4, 5):
        raise ConfigError("[voice] voice_agc must be a hamlib AGC setting from 1 to 5")

    if not st.control:
        raise ConfigError(
            "[station]: control is required and has no default — 'local' if an "
            "operator is at the control point, 'automatic' if the station answers "
            "on its own. Set control and regulatory under [station] in the station file.")
    choice(st.control, tuple(c.value for c in Control), "[station]", "control")

    if not st.regulatory:
        raise ConfigError(
            "[station]: regulatory is required and has no default. 'part97' applies "
            "configured emission limits (add licence = \"general\"|…), or "
            "'unregulated' applies no emission limits (add because = \"…\").")
    cfg._profile()  # raises ValueError naming the profile, and validates its settings
    ale = cfg.protocols.get("ale")
    if ale is not None and ale.enabled:
        check_linking_protection(st.regulatory, ale.lp_level)

    choice(st.id_mode, ("mode", "cw", "none"), "[station]", "id_mode")
    for name in ("closing_cwid", "id_reminder", "id_in_mail", "recognize", "upgrade"):
        if not isinstance(getattr(st, name), bool):
            raise ConfigError(f"[station] {name} must be a bool")
    if not isinstance(st.mark, (list, tuple)) or any(mode not in MARK_MODES for mode in st.mark):
        raise ConfigError(f'[station] mark must be a list drawn from {", ".join(MARK_MODES)}. [] marks nothing.')
    vara = cfg.protocols.get("vara")
    if st.idcall != "":
        try:
            identification.validate_call(st.idcall, "[station] idcall")
        except ValueError as exc:
            raise ConfigError(str(exc)) from exc
    if st.mycall and vara is not None and vara.enabled:
        try:
            identification.check_vara_call(st.mycall, "[station] mycall")
        except ValueError as exc:
            warn_config(f"{exc}; VARA will not start")
    _check_client_sid(st.client_sid, "[station]")

    if isinstance(audio, Audio):
        if not 0 <= audio.tx_drive <= 1:
            raise ConfigError(f"[audio]: tx_drive {audio.tx_drive} must be between 0 and 1")
        lo, hi = cfg.audio_calibration.get("gain_range", GAIN_RANGE)
        if not lo <= audio.input_gain <= hi and "gain_range" in cfg.audio_calibration:
            warn_config("[audio]: input_gain outside configured gain_range; retaining operator value")
        elif not lo <= audio.input_gain <= hi:
            raise ConfigError(
                f"[audio]: input_gain {audio.input_gain} is outside {lo}–{hi}. The "
                "measured working point at this station is 0.040; a hot input "
                "presents as a working radio that decodes nothing.")

    enabled = {n: p for n, p in cfg.protocols.items() if p.enabled}

    if enabled and not audio.output and isinstance(audio, Audio):
        raise ConfigError(
            "[audio]: output is required when any protocol is enabled. An unset "
            "device means the system default, which is the built-in speakers.")

    if cfg.wmhi.port:
        if type(cfg.wmhi.port) is not int or not 1 <= cfg.wmhi.port <= 65534:
            raise ConfigError("[wmhi]: port must be 1 to 65534, or 0 for none")
        if not isinstance(cfg.wmhi.modes, tuple) or not set(cfg.wmhi.modes) <= set(WMHI_PROTOCOLS):
            raise ConfigError("[wmhi]: modes must be a list of " + ", ".join(WMHI_PROTOCOLS))
        modes = [name for name in cfg.wmhi.modes or WMHI_PROTOCOLS if name in enabled]
        if missing := set(cfg.wmhi.modes) - set(modes):
            raise ConfigError(f"[wmhi]: {', '.join(sorted(missing))} is not enabled under [protocols]")
        if not modes:
            raise ConfigError("[wmhi]: no mode that has WMHI is enabled")
        if cfg.wmhi.calls_in not in ("", *modes):
            raise ConfigError("[wmhi]: calls_in must be one of its modes")
        for name in modes:
            if not enabled[name].host or enabled[name].host.endswith("-managed"):
                raise ConfigError(f"[wmhi]: [protocols.{name}] needs a host that is not managed")

    seen: dict[int, str] = {st.port: "station"}
    for name, p in enabled.items():
        for port in (p.cmd_port, p.data_port, p.kiss_port, p.port,
                     p.wmhi_port, p.wmhi_port and p.wmhi_port + 1):
            if not port:
                continue
            if port in seen:
                raise ConfigError(
                    f"[protocols.{name}]: port {port} is already used by "
                    + ("[station]" if seen[port] == "station" else f"[protocols.{seen[port]}]"))
            seen[port] = name
    for port in (cfg.wmhi.port, cfg.wmhi.port + 1) if cfg.wmhi.port else ():
        if port in seen:
            raise ConfigError(f"[wmhi]: port {port} is already used by "
                              + ("[station]" if seen[port] == "station" else f"[protocols.{seen[port]}]"))

    # There was a guard here comparing the PTT port against the CAT port. It could
    # never fire: the daemon holds the CAT device and does not tell us which one,
    # so the comparison was always against an empty string. A check that cannot
    # fail reads as protection and is not, so what protects that boundary now is
    # stated where it happens — `hfmodem rig --preflight` prints the device about
    # to be keyed and by what method, and the arm gate refuses a daemon that owns
    # PTT itself.
    if rig.ptt.backend == "rigctld":
        raise ConfigError(
            "[rig.ptt]: backend = \"rigctld\" is not supported; the station keys "
            "the radio itself. Use backend = \"rts\" with the PTT "
            "interface's own port.")
    choice(rig.ptt.backend, ("rts", "i2c", "cat", "vox"), "[rig.ptt]", "backend")
    if rig.ptt.backend == "vox" and cfg.selected_rig != "generic":
        raise ConfigError('[rig.ptt]: backend = "vox" is for [rig] model = "generic"')
    choice(rig.rx_width, ("fixed", "follow"), "[rig]", "rx_width")
    choice(rig.ptt.line, ("rts", "dtr"), "[rig.ptt]", "line")
    # Register 12 belongs to the X6100's own board, and only under its guard.
    if (rig.ptt.backend == "i2c") != (rig.cat == "x6100_base"):
        raise ConfigError('[rig]: cat = "x6100_base" and [rig.ptt] backend = "i2c" '
                          'go together, as the x6100_onboard profile sets them')
    if (cfg.selected_rig != "generic" and cfg.resolved_profile.get("ptt_backend") == "cat"
            and (rig.cat != "x6100_pc" or rig.ptt.backend != "cat")):
        raise ConfigError(f'[rig]: profile {cfg.selected_rig} requires cat = "x6100_pc" '
                          'and [rig.ptt] backend = "cat"; the old civ path is unsupported')
    generic_cat = cfg.selected_rig == "generic" and rig.cat == "rigctld"
    if not generic_cat and (rig.ptt.backend == "cat") != (rig.cat == "x6100_pc"):
        raise ConfigError('[rig]: cat = "x6100_pc" and [rig.ptt] backend = "cat" '
                          'must be selected together; X6100 PC profiles do not support cat = "civ"')
