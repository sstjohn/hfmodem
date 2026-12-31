# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""The log lines a report may give as they are.

A line is kept only when one of these forms accounts for all of it, from its
first character to its last. The words are the form's own. What varies is
`<named>`, and each name stands for a number within a range, a time, a callsign
or a choice written out here. `<quote>` and `<octets>` stand for traffic a line
quotes, and only its length is given. `{a|b}` is a choice, and `{a|}` may be absent.

Never add a name that takes free text: an old log may hold a stranger's message
on a line of its own, worded to look like one of these.
"""
from __future__ import annotations

from datetime import datetime
from functools import lru_cache
import re

from hfmodem.core.identification import parse_id_label

#: Prefixes the ITU gives out: two letters, a letter and a digit, a digit and a letter, or one of eight letters.
CALLSIGN = (r'(?:[A-PR-Z][A-Z]|[A-PR-Z][2-9]|[2-9][A-Z]|[BFGIKMNRW])\d{1,3}[A-Z]{1,4}'
            r'(?:-(?:1[0-5]|\d|[TRLX]))?(?:/(?:P|M|MM|AM|A|QRP|\d))?')
_UTC = r'20\d\d-[01]\d-[0-3]\d[T ][0-2]\d:[0-5]\d:[0-5]\d(?:[.,]\d{1,6})?(?:Z|\+00:00)?'
_WORD = r'(?:[A-Za-z]\d{1,2}|None|BREAKIN)'

#: Numbers: the least, the most, and the unit that follows.
_NUMBERS = {
    'n': (0, 9999, ''), 'counter': (0, 127, ''), 'big': (0, 99999, ''), 'sample': (-10**6, 1_999_999_999, ''), 'ratio': (-10, 10, ''),
    'factor': (0, 99999, ''), 's': (-100_000, 99_999_999, ''), 'ms': (-1_000_000, 1_000_000, ''),
    'hz': (-30_000, 30_000, ''), 'dial': (100_000, 60_000_000, ''), 'db': (-200, 200, ''),
    'percent': (0, 1000, ''), 'watts': (0, 2000, ''), 'baud': (10, 9600, ''), 'level': (0, 999, ''),
    'bytes': (0, 9_999_999, ''),
}
#: Everything else that varies.
_CHOICES = {
    'call': CALLSIGN, 'utc': _UTC, 'moment': r'-?\d{1,8}\.\d{3}',
    'word': _WORD, 'hex': '0x[0-9A-Fa-f]{1,5}', 'octet': '0x[0-9A-Fa-f]{1,2}', 'bits': '[01]{20}',
    'bool': 'True|False|None',
    'state': r'I[RS]S_(?:DATA_ACK|DATA|LADDER|CLOSE|HOLD|GRANT|ANSWER|BREAKIN)|DOWN',
    'mode': r'PACTOR-[1-4]|[Pp][1-4]', 'link': 'DISCONNECTED|CONNECTING|CONNECTED|DISCONNECTING',
    'cs': r'CS[1-6]|ACK|REQ|NAK|SPEED-UP|CYCLE-TOG|BREAK-IN|CHANGEOVER', 'sl': r'SL(?:10|[1-9])',
    'role': 'iss|irs|ISS|IRS', 'who': r'modem|daemon|witness|gate|power|sense|rx-level|cat-free',
    'reason': ('proposal|CRC|prefix|our key|accepted|budget|body unread at decision|repeat request|peer kind|'
               'filter-windows|status|unheard|capture-gap|below-coherence|no-walsh|decoded|None'),
    'phase': 'their turn|our turn|awaiting greeting|awaiting proposal answer|exchange|finished',
    'stage': ('awaiting greeting|our turn|their turn|awaiting proposal answer|receiving|sending|complete|failed|closed|'
              'exchange|finished'),
    'form': (r'normal|short|long|chirp|body|word'), 'reader': r'(?:read|watch)_[a-z]+(?:_[a-z]+){0,2}',
    'fragment': r'(?:lead|tail)[+-]?\d{0,3}(?:, (?:lead|tail)[+-]?\d{0,3})?',
    'ardop': (r'(?:4FSK|4PSK|8PSK|16QAM|8FSK|16FSK)\.\d{3,4}\.\d{2,3}S?(?:\.[EO])?|ConReq\d{3,4}[MF]|ConAck\d{3,4}|'
              r'(?:DataACK|DataNAK|DISC|END|IDLE|BREAK|IDFrame|ID)'),
    'vara': (r'(?:session|connect|connected|link)(?:-(?:turn|release|idle|short|over|nak|ack|request|response|responder|'
             r'setup|final|grant|poll|busy|\d{3,4})){1,5}'),
}
#: What is given by its length alone: a quotation, and bytes in hexadecimal.
_QUOTES = {'quote': r'''b?'.*'|b?".*"|\[\{.*\}\]|\[\]''', 'octets': '[0-9A-Fa-f]*'}
_COUNT = r'[-+]?\d{1,12}(?:\.\d{1,20})?(?:e-\d\d)?'

_MS = ('allowance_ms budget_ms elapsed_ms decode_ms prefix_ms placement_ms tail_ms read_cost_ms capture_lag margin feed mail '
       'prepare prepare_idle p4-hold total control scan tracked sl1 sl2 combine compute chirp_decode changeover_body emit_wait '
       'refine presence field_timing long long_body long_header long_prepare sf8_prepare read_partial read_repeat_answer '
       'read_repeat_short read_request_head read_turn_word read_window watch_extent watch_long_prepare watch_partial '
       'watch_sf8_prepare watch_window')
_PLAIN = ('a accepted_target acknowledged agreement answer_count application_remaining attempt available_s b breakins '
          'candidates carriers ch5 ch12 coherence copies copy corrected_bits count counter credited_source_bytes current_slot '
          'deferred delivered_bytes due end epoch extent_s first generation header_score held_at held_control held_status '
          'iteration iterations key lattice level level_stop local_due match members missed_slots new_source_bytes '
          'nominal_due opportunity overlap_correlation peak_db peer polarity remaining remaining_source_bytes '
          'replayed_source_bytes reply-copy reply-repeat repeat responds_to retained_carriers retired_setup retry rq seq '
          'skipped_members slot speedlevel_hint start status symbols tau tier timing_offset_s trainings type unread '
          'unsupported value walsh watermark key_seq tx_seq mono_s waveform_samples capture_samples buffer_samples '
          'cursor on ok rig below')
_FACTS = {name: r'(?:<ms>(?:\+<ms>){0,6}(?:ms)?|None)' for name in _MS.split()}
for _name in _MS.split():
    _FACTS[_name + '_cpu'] = _FACTS[_name + '_wait'] = _FACTS[_name]
_FACTS |= {name: '(?:<sample>|None)' for name in _PLAIN.split()}
_FACTS |= {
    'accepted': '<bool>', 'budget_overrun_keyable': '<bool>', 'crc_valid': '<bool>', 'current_slot_accepted': '<bool>',
    'duplicate': '<bool>', 'energy': '<bool>', 'presence_rank': '<bool>', 'qualified': '<bool>', 'refused': '<bool>',
    'relaxed': '<bool>', 'resegmented': '<bool>', 'runs_on': '<bool>', 'timely': '<bool>', 'probe': '<bool>',
    'p4_probe_t27_normal_short': '<bool>', 'p4_after_t27_normal_short': 'up|down', 'slot_accepted': 'true|false',
    'repeat': '<bool>|<n>', 'status': '<octet>|<level>|None|<word>', 'word': '<hex>|<word>', 'decoded-word': '<hex>',
    'bits-lsb-first': '<bits>', 'decoded-bits-lsb-first': '<bits>', 'cfo': '<hz>(?:Hz)?', 'CRC': 'valid|invalid',
    'counter': '<n>|None|-', 'expect': 'word|packet|WORD|PACKET', 'expected': '<word>', 'heard': '<word>',
    'register': '<word>', 'form': 'None|<n>|<form>', 'kind': '<form>', 'format_hint': 'None|sf8|normal',
    'header': r'A|B|\?|rq|new', 'crc_ticks': '<n>/<n>', 'grants': '<n>/<n>', 'silent': '<n>/<n>', 'try': '<n>/(?:<n>|inf)',
    'link': 'stock-loss|<s>/<s>s', 'key': '<s>|none', 'method': 'adjacent-training', 'phase': '<phase>',
    'preparation': 'prepared|unprepared', 'policy': 'up',
    'purpose': ('repeat-request|slot-hold|fill|peer-grant|counter-request|counter-body|peer-counter|refuse-form|'
                'close-request'),
    'reason': '<reason>', 'result': 'prepared|retryable|finished', 'stage': 'single|sum|inline|refine|partial|dropped',
    'state': '<state>|unread|unique|repeat|incomplete', 'verdict': 'ack|refused|repeat|ambiguous|keyed-ahead',
    'source': 'current CRC|previous CRC|unsupported|peer control|tracked <sl>',
    'backlog_exit': '<sample> samples \\(<ms>ms\\)', 'backlog_entry': '<sample> samples \\(<ms>ms\\)',
    'payload': '<bytes>B', 'event': 'key_request|key_return|tx_entry|play_start|play_return|tx_return',
    'age': '<s> s', 'keyed-by': '<call>', 'ack': '<bytes>',
}

_CLOCK = '{TX meters|TX METERS}: peak {<watts> W|unread}, ALC {<ratio>|unread} over <n> reads in <s> s'
_ROT = ' | rot   <ms> ms (measured P3 pulse offset; no P1 read-anchor verdict)'
_TIMES = '{  TX <hz> Hz|}  (<s>s)'
_SHORT = ('PTT LEAD SHORT at <ms> ms of the <ms> this rig is set for (the holdback, spent reading up to the key instant; costs '
          'no head on this rig -- see test_txhead)')
#: What a transmission is called, on its own line and in the record of its keying.
LABELS = (
    'connect->{ |}<call>', 'P1 pkt#<n> <baud>Bd <bytes>B', 'P4 LINK {word|short|long|body|chirp|normal}{ <word>| <counter>|}{ |  |}',
    '{SL1-long|<sl>} {LONG |}pkt <bytes>B{ status=<octet>|}', '<sl> ENTRY <bytes>B <ms>ms P3 status=<octet>',
    '<cs>{ <cs>|}{ seq=<n>|} [<fragment>]', '<cs>{/<baud>Bd|}', 'P3 TERMINAL marker VH<n> (await <cs>)',
    '{QRT|CW ID|break|marker}', '<ardop>', '<vara>',
)
#: The lines themselves, without the time, level and `... x5:` that may come before.
LINES = (
    '[transcript <utc>]', '[<bytes> lines from outside this contact are left out]',
    'PTT {ON|OFF}{ -> line{ (reads {low|high})|}|}', 'PTT LINE {low|high}', 'PTT {on|off}.', 'CLEANUP COMPLETE',
    'keying line handed back \u2014 reads {LOW|HIGH} (PTT {down|up})', 'force unkey (shutdown)',
    'CLAIM {INHERITED|CLOSED|ADMITTED|PENDING <who>}', 'Recording: {everything|contacts|off} ({inherited|station})',
    'cycle <big>: state <link>', '', 'TX[<big>] <label>' + _TIMES + '  -- keying{ ack=<bytes> bytes|}',
    '[ack] peer ack=<bytes> bytes', 'mail received: <bytes> <bytes> of <bytes> bytes',
    'HOLD <big> RX (quiet)', 'HOLD RX <s>  {cs|unassigned}       {<cs>{/<baud>Bd|}|anchor}  (<n> bit errors, {tracked|{<mode>, |}{read '
    'at the grid, |}shift {normal|inverted}}){ counting|}',
    'HOLD RX (<sl> pre-key) <sl> DATA <bytes>B status=<octet> (seq=<n> type=<n>) <quote>  [CRC-VALID, <sl> pre-key]',
    'RX (nothing decoded) -- peak <factor>x median, longest run <ms> ms -- {nothing at the FSK tones above the band noise|'
    'energy at the FSK tones, not a control signal\'s length{; not attributed (a burst we could not read and interference read '
    'alike here)|}}',
    'RX (nothing decoded) -- peak <factor>x median, longest run <ms> ms, <n> burst(s) of control-signal length -- CLOSE, keep '
    'this capture',
    '!! RX <percent>% SATURATED -- lower the input gain on the modem\'s own capture device: `tools/codec_gain.py --device <name> '
    '--set`, or [audio] input_gain in the station file. NOT the rig\'s AF, which drives the speaker tap and not this feed.'
    '{ Clipping can impair decoding; this reading does not establish peer silence.|}',
    'BUSY {ON|OFF}: floor <db> dBFS, frame <db> dBFS, held <s>, open <bool>, band <db> dB over flanks, floor <db> dB, '
    'epoch <n>, sample <sample>',
    _CLOCK, 'TX power: RFPOWER <ratio> -> <watts> W setting{ (not measured RF output)|}',
    'cycle budget: settle <s> + packet <s> = <s> keyed of <s> s, leaving <ms> ms clear; holds an answer whole for d <n>-<n> ms, '
    'of which <n>-<n> can be read, against a measured peer at <n>-<n> (median <n>); TX offset <s> assumes d <n> ms',
    'LOAD ADVISORY: load average (1/5/15 min)=<n>/<n>/<n>; logical CPUs=<n>{; advisory only, no timing guarantee|}.',
    'WITNESS GAP: the receiver dropped <s> s of audio <s> s in; the recording keeps the gap where it fell.',
    'dial <dial>{ verified|, mode {PKTUSB|PKTLSB|USB|LSB} <big>, ptt {0|1}}', '{VFO-A|AGC off|IPO|DATA-U} verified',
    'width <big> verified', 'roofing filter <big> verified', 'IF shift <hz> Hz verified', 'other functions on: TUNER',
    'receive and transmit are on the dial: RIT <hz>, XIT <hz>, no split',
    'rig meters: STRENGTH <db>, RAWSTR <n>, ALC <n>, SWR <n>', 'P3 readers warmed in <ms> ms',
    'before the gate: launch <n>s, daemon <n>s, power <n>s (<n>s since launch)',
    'host: <s> s since boot, <n> threads in this process', 'CAT note: CAT reply timed out',
    '\x1b[1m== {PACTOR-1|ARDOP mail|VARA} <call> {->|<->} <call>, centre <dial> (dial <dial>){, BW<n>|}\x1b[0m',
    'rig dial <dial> Hz  (signal centre ~<dial> Hz)  TX drive <ratio> peak, PTT settle <s>s, cycle <s>s, transmit latency '
    'correction <ms> ms; reference evidence: rig/audio chain {unmeasured|measured}',
    'receiver readback: {PKTUSB|PKTLSB|USB|LSB} <big> Hz (requested <big>); nominal width verified{, IF/DSP/calibration unknown|}',
    'connecting <call> -> <call> ...', 'mail: stage <stage>', 'mail: {nothing moved|NO LINK}',
    '{Ctrl-G or |}Ctrl-C: close the link cleanly (<n> s max). {Press|Ctrl-C} again: unkey and stop now',
    '{Closing the link|Stopping the call}. This can take up to <n> s. Ctrl-C stops at once.',
    'Still closing the link, up to <n> s left. Ctrl-C stops at once.', 'QRT already in progress',
    '{Ctrl-G: close the link cleanly (<n> s max). |}Ctrl-C: unkey and stop now', 'operator QRT: closing the link',
    'Ctrl-C: stop at once; nothing is keyed until the call begins', 'mail: operator QRT \u2014 closing the link',
    'closed cleanly', 'stopped calling; no link was up', 'stopped at once; the link was not closed',
    'QRT not confirmed in <n> s; stopped locally',
    'WITNESS RECONNECT FAILED: ConnectionRefusedError: [Errno 61] Connection refused',
    '!! TRANSMIT ARMED -- a licensed operator must be on frequency; keep <=50 W',
    'WITNESS LEVEL: peak <ratio> rms <ratio>; fixed scale 1', 'receiver rms <ratio> -> {LIVE|QUIET}, {not |}transmitting',
    'capture clock: <sample> samples (<s> s), <n> xruns, <n> TX underruns, <hz> ppm vs the system clock (fit sigma <ratio>) -- '
    'and no loss we can see{, which is as far as this goes: the count is anchored on the converter\'s own timestamps and says '
    'nothing about capture lost upstream of them|}',
    'post-TX level threshold from <s> s after our last transmitted sample (the cursor stands at <s>); reference reply timing '
    '<s> s, observation window <s> s{ \u2014 this is not a detected peer reply|}',
    '== <state> (was <state>)', '<s>  <cs>{/<baud>Bd|}  (<mode>)',
    # PACTOR's grid
    '[grid] RF started <ms> ms from the slot boundary, its audio <ms>; PTT keyed <s> s for <s> s of audio, both <ms> ms early for '
    'this station\'s uncompensated loop latency{ -- ' + _SHORT + '|}',
    _SHORT,
    '[grid] RF started with no slot yet to aim at; PTT keyed <s> s for <s> s of audio, both <ms> ms early for this station\'s '
    'uncompensated loop latency',
    '[grid] {slot <big> boundary @ sample <sample>|hold <big> slot <big>}, CS due @ <sample>{ (nominal, not acquired)|}; captured <s> '
    's, bridged <ms> ms{, RX end <sample>|}{, off-grid <ms> ms|}{, keyed from the decode (RF line above)|}{ -- HUSHED, not keying|}',
    '[grid] NO CONTROL SIGNAL -- nothing heard for <big> cycle(s); {calling on a grid nothing has answered yet|staying '
    'on the air, because {the link is up and silence cannot place the grid better than that|this grid has been answered before and '
    'silence cannot place the grid better than that}} -- mode <mode> <role> '
    'in <link>; {no control word has been read this session|last control {<hex>/unassigned|<cs>{/<baud>Bd|}}{ at anchor|} (<n> bit '
    'errors, {tracked|<mode>}{, shift {normal|inverted}|}) @ <s> s}; nothing reached the ARQ as a codeword this cycle; scheduler on '
    '{the free-running transmit grid alone, no turnaround held|the tracked <mode> answer clock @ sample <sample>}',
    '[grid] the <cs>{/<baud>Bd|} we decoded at sample <sample> answered this cycle -- the onset detector found nothing where the '
    '<mode> clock puts an answer, and a <mode> peer does not answer there -- mode <mode> <role> in <link>; last control '
    '<cs>{/<baud>Bd|}  (<n> bit errors, {tracked|<mode>}) @ <s> s; the ARQ was given <cs>{ <cs>|}; scheduler on the tracked <mode> '
    'answer clock @ sample <sample>',
    '[grid] SLOT <big> IS GONE -- the cycle overran its own key instant by <ms> ms{ (<ms> ms on the bare clamp)|}, so the carrier could '
    'not come up on it. Keying on slot <big> instead and listening until then; the grid has not moved.',
    '[grid] armed <cs> for slot <big> cancelled{ before its PTT: rearming <cs>|: replaced by committed <cs>{ <cs>|}{ seq=<n>|} '
    '[<fragment>]}',
    '[grid] <cs> rearmed for slot <big> in place of <cs>, its audio at <sample>: the decode chooses the word until the DAC\'s notice',
    '[grid] held the grid -- no control signal when it is due, nothing heard (<n> of <n>)',
    '[grid] <cs> {<cs> |}{seq=<n> |}[<fragment>] committed <ms> ms ahead of the DAC\'s notice',
    '[grid] <cs> armed for slot <big>, its audio at <sample>: the decode chooses the word until the DAC\'s notice',
    '[grid] P3 receive position {from CRC-valid frame|unconfirmed this cycle}',
    '[grid] d <ms> ms @ sample <sample>: error <ms> ms (edges <ms>), window <ms> ms',
    '[grid] TURNAROUND ACQUIRED @ sample <sample>: d = <ms> ms after our data ends (edges <ms> ms), corroborated in cycle <big>; '
    'the transmit grid is held',
    '[grid] keying {on|late}', '[predict] the <cs>{/<baud>Bd|} we read at <s> s, repeated on its own raster, ends <ms> ms before our '
    'carrier comes up -- clear',
    '[clear] a burst at the FSK tones {ended <ms> ms before our carrier came up|started <ms> ms after our carrier dropped} '
    '(<ms> ms of it){; not attributed|}',
    '[<mode>] frame @ <sample> (<sl> pre-key), {long|short}, primary RX <hz> Hz',
    '[<mode> timing] {post |}hold <big>{, RX end <sample>|}; <facts>{ <calls>|}', '[<mode> stage] slot <big> <facts>',
    # PACTOR-3
    '[ack] P3 pulse centers <facts> audio <facts> last decoded peer frame <facts>',
    '[ack] {P3 |}key-dataend   <ms> ms (CRC frame @ <sample>{; raster @ <sample>, this reading <ms> ms off it|}); elapsed <ms> ms, '
    '<n> whole cycle(s)' + _ROT,
    '[ack] free-running -- no tracked onset this cycle' + _ROT,
    '[traffic] {TX|RX} payload <bytes>B hex=<octets> bytes=<quote>', '[traffic] TX field (data+fill+status+CRC, before FEC) hex=<octets>',
    '[traffic] RX information (data+fill+status, before CRC) hex=<octets>',
    '[traffic] {TX|RX} P3 {<sl> {DATA|ENTRY}|CHANGEOVER fixed 2-carrier} {short|long}/<s>s <facts> [{CRC-ENCODED|CRC-VALID}]',
    '[traffic] {TX|RX} P3 <cs>{ <cs>| REPEAT| REPEAT/await| UNCONFIRMED|} <facts> <baud>Bd DBPSK ch5+ch12 <facts>',
    '[speed] TX <cs> requests peer data <sl> -> <sl>; awaiting a decoded packet at the new level',
    '[speed] {TX|RX} data {<sl>|unknown} -> <sl> observed',
    '[host] rx CS {ACK|REQ|SPU|CYC|BRK|NAK}', '[host] state <link> -> <link>', '[host] changeover -> {IRS|ISS}', '[host] connect burst -> <call>',
    '[host] P3 presence <facts>', '[host] mail progress <facts>', '[host] rx data <bytes>B: <quote>',
    '[host] somebody still transmitting -> not counting this retry',
    '[host] P3 transmit turn starts at <sl>; awaiting peer <cs>',
    'RX codeword at d = <ms> ms DISCARDED -- <factor>x in-band against the <factor>x a transmission stands at; read out of this '
    'window\'s own noise',
    # PACTOR-4
    '[p4 received]', '[p4 key] at <s> <ms>ms after decision, admission margin <ms>ms', '[p4 cycle] after decision <facts>',
    '[p4 {over|query}] at <s> <facts>', '[p4 decision] <state> <facts>',
    '[p4 detail] {normal-decode|sf8 prepare|long prepare|long-engine|long decode|body decode|short decode|sf8-long|long-candidate|'
    'long-header|normal-header|normal-answer|long-answer|acked-repeat|repeat-request|source-accept|source-replay|'
    'normal-equalizer-retry|answer-deferred|off-turnaround|peer-control-no-progress|IssAck|IrsAck|held|held-same|turn|step-down|'
    'epoch closed|status-rejected}{ at <moment>|}{ <facts>|}',
    '[p4 link] Keyed {word <word>|<form>} <facts> payload=<quote> at <s> <facts>',
    '[p4 link] {<form>|<word>} at <s> responds to key <s> (<s>s)',
    '[p4 link] {word <word>|<form> {-|A|B}|short <word>/{A|B}} {new|confirmed|extended|enriched|expired|contradicted} at <s> '
    '{provisional |full |}<facts>',
    '[p4 link] no live packet at <s>; silent <n>/<n>, <facts> reader_results=<quote>',
    '[p4 frame] <form> at <s> status={<octet>|<n>} data=<octets>',
    '<s> \u2192 {<form>|<word>}{ <word>|}{ c<n>|}{ <octet>|}{ <quote>|}{ ({empty, |}try <n>/{<n>|inf}{, breakins <n>|}{, unread total <n>|})|'
    ' (ack c<n> of <s>{, breakins <n>|}{, unread total <n>|})| (bootstrap seed; current slot unread, unread total <n>)|'
    ' (unread total <n>)|}',
    '<s> \u2190{ <form>|}{ <word>{?|}{/{A|B}|}|}{ + body|}{ c<n>|}{ <octet>|}{ hdr {A|B}|}{ CRC {ok|failed}|}{ <quote>|}'
    '{ ({unconfirmed|repeat \u00d7<n>|repeat \u00d7<n>, identical|{CRC failed, |}silent <n>/<n>|CRC failed})|}',
    '<s> \u2190 no decoded reply (expected {word|packet}, silent <n>/<n>)',
    # ARDOP and VARA
    'RX funnel over <s> s: LeaderDetects=<big>  Good Frame Type Decodes=<big>  Failed Frame Type Decodes=<big>{  Frames reported=<big>|}',
    'TX <ardop> <s>s{ ack=<bytes> bytes|}', 'RX <ardop>{ quality <n>|}', 'rate holds <ardop> (peer quality avg <n> over <n> ACKs): <n> ACKs needed to leave a rung',
    '<n>s    <db> dB  {busy|CLEAR <n>}  shape',
    'tx <vara>{ keyed-by=<call>|}', 'rx burst with <n> symbols \u2014 not an MFSK handshake burst',
    'queued <bytes> bytes as <n> block(s)', 'delivered <bytes> payload bytes to the host{ over=<n>|}',
    'rx DATA acknowledged ack=<bytes>/<bytes> bytes', 'answering again for over #<n>{: final|: continue|: frame10|}{ over=<n>|}',
    'turn released to <call> \u2014 <n> block(s) queued', '<n> block(s) queued \u2014 asking <call> for the turn we hold (<n> polls)',
    'rx <call>\'s over at level <n> (asked <n>)', 'rx connect-response confirmed for <call>, level <n>',
    'no answer to our over \u2014 queried <call> (<n>/<n>)', 'tx NAK (<n>/<n>) \u2014 unread window still missing',
    'rx session-idle-response \u2014 the peer is listening', 'rx wideband burst but no link-setup decoded \u2014 waiting',
    'timing <facts>', 'BAND <n> m <dial> Hz', 'RX: busy detector clear', 'RX: channel busy; no frame identified by BUSY alone',
    'TX ended: PTT OFF', 'TX buffer empty', 'TX buffer: <bytes> bytes pending',
    'channel busy', 'channel clear', 'transmission ended', 'nothing waiting to send', '<bytes> bytes waiting',
    'Traceback (most recent call last):',
)
#: What the modem's host interface says and is told, on the same terms.
HOST = (
    'OK', 'WRONG', 'PENDING', 'CANCELPENDING', 'IAMALIVE', 'READY', 'DISCONNECT', 'DISCONNECTED', 'ABORT', 'CLEANTXBUFFER',
    'LINK {REGISTERED|UNREGISTERED}', 'MISSING SOUNDCARD', '{BUSY|PTT|CHAT|TUNE} {ON|OFF}', 'LISTEN {ON|OFF|CQ}',
    'PUBLIC {ON|OFF}', 'COMPRESSION {OFF|TEXT|FILES}', '{WINLINK|P2P} SESSION', 'BW{500|1200|2300|2750}',
    'BW{500|2300|2750}MAX{500|2300|2750|}',
    'UNANSWERED <call> <n>', 'BUFFER <bytes>',
    'SN <db>', 'BITRATE (<n>) <big> BPS', 'RETRIES <n>', 'MYCALL <call>{ <call>|}{ <call>|}{ <call>|}{ <call>|}',
    'CONNECT <call> <call>{ VIA <call>{ <call>|}|}', 'CONNECTED <call> <call>{ <n>|}', 'CQFRAME <call> <n>', 'REGISTERED <call>',
    'ENCRYPTION {DISABLED|READY|ENABLED}',
)

_LEAD = re.compile(rf'(?P<time>{_UTC} (?:(?:INFO|WARNING|ERROR) )?)?(?P<space> {{0,12}})(?P<again>(?:\.\.\. )?x\d{{1,5}}:? {{1,6}})?', re.ASCII)
_NAME = re.compile(r'<([a-z]+)>')
LONGEST = 20_000


def _number(text, low, high):
    return low <= float(text) <= high


class Form:
    """One form, as an expression for the whole line and a check for every part of it that varies."""

    def __init__(self, source):
        self.checks, self.quotes = [], []
        self.pattern = re.compile(self._compile(source, literal=True), re.ASCII)

    def _part(self, name):
        if name in _QUOTES:
            self.quotes.append(self._group(name))
            return f'({_QUOTES[name]})'
        if name == 'label':
            self._group('label')
            return '(.*?)'
        if name == 'facts':
            self._group('facts')
            return r'(\S.*?)'
        if name == 'calls':
            row = r'\(\d{1,10}, \d{1,5}, -?\d{1,6}\.\d{1,6}, -?\d{1,6}\.\d{1,6}\)'
            return rf'callbacks\(sample,frames,wall_ms,adc_ms\)=\[(?:{row}(?:, )?){{0,400}}\]'
        if name in _NUMBERS:
            self._group(name)
            return f'({_COUNT})'
        return f'(?:{_CHOICES[name]})'

    def _group(self, name):
        self.checks.append(name)
        return len(self.checks)

    def _compile(self, source, literal):
        """`source` as an expression; its words are escaped when they are `literal`."""
        out, at, depth = [], 0, 0
        while at < len(source):
            name = _NAME.match(source, at)
            if name and (name[1] in _NUMBERS or name[1] in _CHOICES or name[1] in _QUOTES or name[1] in ('label', 'facts', 'calls')):
                out.append(self._part(name[1]))
                at = name.end()
                continue
            char = source[at]
            at += 1
            if not literal:
                out.append(char)
            elif char == '{':
                depth += 1
                out.append('(?:')
            elif char == '}':
                depth -= 1
                out.append(')')
            elif char == '|' and depth:
                out.append('|')
            elif char == ' ':
                while source[at:at + 1] == ' ':
                    at += 1
                    char += ' '
                out.append(' ' if char == ' ' else ' {1,12}')
            else:
                out.append(re.escape(char))
        return ''.join(out)

    def keep(self, text, withheld):
        """`text` with what it quotes replaced by its length, or None where it is not of this form."""
        found = self.pattern.fullmatch(text)
        if not found:
            return None
        for group, name in enumerate(self.checks, 1):
            part = found[group]
            if part is None or name in _QUOTES:
                continue
            if not (label(part) if name == 'label' else _facts(part) if name == 'facts'
                    else _number(part, *_NUMBERS[name][:2])):
                return None
        for group in reversed(self.quotes):
            if found[group]:
                text = text[:found.start(group)] + withheld(found[group]) + text[found.end(group):]
        return text


class _Fact(Form):
    def __init__(self, source):
        self.checks, self.quotes = [], []
        self.pattern = re.compile(self._compile(source, literal=False), re.ASCII)


@lru_cache(maxsize=None)
def _compiled(kind):
    return [Form(source) for source in {'line': LINES, 'label': LABELS, 'host': HOST}[kind]]


@lru_cache(maxsize=None)
def _fact(name):
    return _Fact(_FACTS[name])


def _is(kind, text):
    return any(form.keep(text, len) is not None for form in _compiled(kind))


_NEXT = re.compile(r'(?:^|(?:[;,]|, |; | )+)([A-Za-z][\w-]*)=', re.ASCII)


def _facts(text):
    """Whether `text` is nothing but listed names, each with a value its name may have."""
    names = list(_NEXT.finditer(text))
    if not names or names[0].start():
        return False
    for here, after in zip(names, [*names[1:], None]):
        value = text[here.end():after.start() if after else len(text)].rstrip(';,')
        if here[1] not in _FACTS or _fact(here[1]).keep(value, len) is None:
            return False
    return True


def label(text):
    if ident := parse_id_label(text):
        return call(ident[0])
    return _is('label', text)


def host(text):
    return _is('host', text)


def utc(text):
    """Whether `text` is a time of day as the programs write one."""
    try:
        return bool(re.fullmatch(_UTC, text, re.ASCII) and datetime.fromisoformat(text.replace(',', '.').replace('Z', '+00:00')))
    except ValueError:
        return False


def call(text):
    return bool(re.fullmatch(CALLSIGN, text, re.ASCII))


def line(text, withheld):
    """A line of a listed form, with what it quotes replaced by `withheld` of it; None for any other."""
    if len(text) > LONGEST:
        return None
    lead = _LEAD.match(text)
    rest = text[lead.end():]
    if lead['time'] and not utc(lead['time'].split(' INFO')[0].split(' WARNING')[0].split(' ERROR')[0].strip()):
        return None
    for form in _compiled('line'):
        if (kept := form.keep(rest, withheld)) is not None:
            return lead[0] + kept
    return None
