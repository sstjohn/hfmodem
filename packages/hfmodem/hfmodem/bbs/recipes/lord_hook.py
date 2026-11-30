# SPDX-License-Identifier: GPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Fail-on-drift edits for the pinned LORD.ts tree; no runtime patch guessing."""
import hashlib
from pathlib import Path

HELPER = r'''// SPDX-License-Identifier: GPL-3.0-only
// SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
import { AsyncLocalStorage } from 'node:async_hooks';
export const hfEnabled = process.env.HF_BBS_HOOK === '1';
type Owner = { session: object; mode: string; depth: number };
const owners = new AsyncLocalStorage<Owner>();
export function hfLine(session: object): boolean {
    const owner = owners.getStore();
    return hfEnabled && owner?.session === session && owner.depth > 0 && owner.mode === 'line';
}
export async function hfRequest<T>(session: object, mode: string, read: () => Promise<T>): Promise<T> {
    if (!hfEnabled) return await read();
    const inherited = owners.getStore();
    if (inherited?.session === session && inherited.depth > 0) {
        inherited.depth++;
        try { return await read(); } finally { inherited.depth--; }
    }
    const owner = {session, mode, depth: 1};
    return await owners.run(owner, async () => {
        try {
            await new Promise<void>((resolve, reject) => process.stdout.write('', error => error ? reject(error) : resolve()));
            process.stderr.write(`HF_BBS ${mode}\n`);
            return await read();
        } finally { owner.depth = 0; }
    });
}
export function hfRows(text: string): string[] {
    if (text.length > 256) throw new Error('BBS line limit');
    const rows: string[] = [];
    while (text.length > 75) {
        const space = text.lastIndexOf(' ', 75);
        const split = space > 0 ? space : 75;
        rows.push(text.slice(0, split));
        text = text.slice(split + (space > 0 ? 1 : 0));
    }
    if (text.length) rows.push(text);
    return rows;
}
export async function hfReadMail(session: object, read: () => Promise<string>, write: (text: string) => void): Promise<string> {
    return await hfRequest(session, 'line', async () => {
        let text = '';
        let overflow = false;
        while (true) {
            const ch = await read();
            if (ch === 'CONNECTION_CLOSED') throw new Error('BBS carrier lost');
            if (ch === '\r' || ch === '\n') break;
            if (ch === '\b' || ch === '\x7f') {
                text = [...text].slice(0, -1).join('');
                write('\b \b');
            } else if (/^[\x20-\x7e]$/.test(ch)) {
                if (text.length < 256) text += ch;
                else overflow = true;
                write(ch);
            }
        }
        if (overflow) throw new Error('BBS line limit');
        return text;
    });
}
'''

# (file, pinned read line, receiver, session owner)
PAUSE_SITES = (
    ('src/core/io/Output.ts',208,'this.requireIo','this.session'),
    ('src/core/io/Output.ts',445,'this.requireIo','this.session'),
    ('src/core/locations/Blackjack.ts',188,'this.io','this.io.input.session'),
    ('src/core/DailyMaint.ts',137,'this.io','this.io.input.session'),
    ('src/core/DailyMaint.ts',528,'this.io','this.io.input.session'),
    ('src/core/DailyMaint.ts',546,'this.io','this.io.input.session'),
    ('igm/sandbar/sandbarDefs.ts',137,'io','io.input.session'),
    ('igm/lotto/lotto.ts',232,'io','io.input.session'),
    ('igm/freeworld2/freeworld2.ts',141,'this.io','this.io.input.session'),
    ('igm/teamlord/teamlordDefs.ts',123,'io','io.input.session'),
    ('igm/outhouse/outhouse.ts',164,'this.io','this.io.input.session'),
)
PAUSES = tuple((file, f"await hfRequest({owner}, 'pause', () => {receiver}.getkey())")
               for file,_,receiver,owner in PAUSE_SITES)

PINS = {
    'src/core/io/Output.ts': '17561e1e78c3237101ee54130a9e9e517545393ddedfd1d7c2ec949a242499fa',
    'src/core/locations/Blackjack.ts': '9f166e23e843c0b5f2c25db56a06bef2dfb883769fcdeae084d85350a44c78eb',
    'src/core/DailyMaint.ts': '7829d59c301525252d1d36e6187d9993eefa43ef712a5a31fea6205940bbba31',
    'igm/sandbar/sandbarDefs.ts': '47765aa454a831a5b82b67b6878b935d367b649fe2cc8194d47fd82a3f0e28ec',
    'igm/lotto/lotto.ts': '45bffb81dba47db644dbbe2bcd874d5bb6b188adf13aa9b7fbbe442d95113b36',
    'igm/freeworld2/freeworld2.ts': '9bd39e7fcdca9816fb16abab0eeafd72f9a76ffc7e1c0c3c05ede46fe9ab2226',
    'igm/teamlord/teamlordDefs.ts': '2e3780da4aea9842439ee8664dcd62979ed17bd63e2fcaa78db2752fd484ebf5',
    'igm/outhouse/outhouse.ts': '3abaeca9d1d6a565f76c3bf9215edcaed708faba435208cf18b1cbb5f1454981',
    'src/core/io/Input.ts': '79010427acd2b9d7eeaec4164e54c42efd9785eddfcdbe8c72d2db1911b4b24b',
    'src/door/DoorSession.ts': '996ffdd2636060d6c0aaa9886f1e6f7e1076a5d568d0fc95f3699cd2550b7c7e',
    'src/core/net/ConsoleSession.ts': '4f2a16bdcc3929ce4a6a50be926ebbcebaa7127deaa33dc0a8135adb5b3f00c1',
    'src/core/net/WebSocketSession.ts': 'aa2786334929cc83637a686363c8163efa8e40f49460c8c06ecc4de9bf597796',
    'src/igm/StdioIgmSession.ts': 'f9f2639efeebb58fccbb5dd44c6a795f4d29b5239e9fbdd6bb15c64c1e8ff529',
    'src/core/net/AuthHandler.ts': '68849cabff631cfd62f4a75700ae8edf7468b46eebe62ee54550cf86610f390a',
    'src/core/GodMode.ts': 'c5eb4d02d9c9f14cf5e73daa7f5471a7be874a7894b31895be692c3b386d939b',
    'src/core/Mail.ts': 'e39c99bbf077eb4a461951983f9b8c4662d5b956a9757e637f52c0fa369494f9',
    'src/core/Game.ts': 'd46896b71700a8b1c39a62c75073459a5da3f94422543ff4dd870d4cbd8f6c22',
    'door.ts': '349e34f6d12f1432433c146d155e35a6da20f5134396626333b31ac27eca7d25',
}


def _replace(source, old, new, count=1):
    if source.count(old) != count:
        raise ValueError('pinned LORD edit drift')
    return source.replace(old,new)


def _method(source, header, begin, owner, mode):
    start = source.index(header)
    end = source.index('\n    }', start)
    at = source.index(begin,start,end)
    return (source[:at] + f"return await hfRequest({owner}, '{mode}', async () => {{\n        "
            + source[at:end] + '\n        });' + source[end:])


def apply(root: Path) -> None:
    originals = {}
    for name, expected in PINS.items():
        path = root/name
        if path.is_symlink() or hashlib.sha256(path.read_bytes()).hexdigest()!=expected:
            raise ValueError('pinned LORD source drift: '+name)
        originals[name] = path.read_text()
    if (root/'src/HfBbs.ts').exists() or (root/'src/util/HfBbs.ts').exists():
        raise ValueError('pinned LORD helper drift')
    edited = dict(originals)
    for name,line,receiver,owner in PAUSE_SITES:
        original = originals[name].splitlines(keepends=True)[line-1]
        old = f'await {receiver}.getkey()'
        if original.count(old)!=1:
            raise ValueError('pinned LORD pause drift')
        replacement = original.replace(old,f"await hfRequest({owner}, 'pause', () => {receiver}.getkey())")
        lines = edited[name].splitlines(keepends=True)
        if lines[line-1] != original:
            raise ValueError('pinned LORD pause drift')
        lines[line-1] = replacement
        edited[name] = ''.join(lines)
    name = 'src/core/io/Input.ts'
    source = edited[name]
    source = _replace(source,'if (now - startTime >= this.timeout)', 'if (!hfEnabled && now - startTime >= this.timeout)')
    source = _replace(source,'if (ch === "/" && this.godMode && !this.godMode.active)',
                      'if (!hfLine(this.session) && ch === "/" && this.godMode && !this.godMode.active)')
    edited[name] = _method(source,'    async getkeyw()', '// In CLI mode', 'this.session','key')
    for name in ('src/door/DoorSession.ts','src/core/net/ConsoleSession.ts',
                 'src/core/net/WebSocketSession.ts','src/igm/StdioIgmSession.ts'):
        source = edited[name]
        if name=='src/door/DoorSession.ts':
            source = _replace(source,"(input).setEncoding('latin1');", "(input).setEncoding(hfEnabled ? 'utf8' : 'latin1');")
            source = _replace(source,"const input = this._input as NodeJS.ReadStream;", "const input = this._input as NodeJS.ReadStream;\n        const decoder = new StringDecoder('utf8');")
            source = _replace(source,"chunk.toString('latin1')", "(hfEnabled ? decoder.write(chunk) : chunk.toString('latin1'))")
            source = "import { StringDecoder } from 'node:string_decoder';\n"+source
            source = _replace(source,'for (let i = 0; i < str.length; i++) {\n                const ch = str[i];',
                              'for (const ch of (hfEnabled ? [...str] : str.split(\'\'))) {')
            source = _replace(source,'for (let i = 0; i < data.length; i++) {\n            const ch = data[i];',
                              'for (const ch of (hfEnabled ? [...data] : data.split(\'\'))) {')
        start=source.index('    async getkey()')
        begin=source.index('\n',start)+1
        token=source[begin:source.index('\n',begin)].lstrip()
        source=_method(source,'    async getkey()',token,'this','key')
        if name=='src/core/net/WebSocketSession.ts':
            source=_replace(source, 'if (str.length > 0) this.print(str);', 'if (str.length > 0) this.print(str);\n        this.flush();')
        source=_method(source,'    async getstr(', 'while (true)', 'this','line')
        source=source.replace('str = str.slice(0, -1);', "str = hfEnabled ? [...str].slice(0, -1).join('') : str.slice(0, -1);")
        source=source.replace('str += ch[0];', 'str += hfEnabled ? ch : ch[0];')
        source=source.replace('this._write(ch[0]);', 'this._write(hfEnabled ? ch : ch[0]);')
        source=source.replace('this.print(ch[0]);', 'this.print(hfEnabled ? ch : ch[0]);')
        source=source.replace('process.stdout.write(ch[0]);', 'process.stdout.write(hfEnabled ? ch : ch[0]);')
        source=source.replace('if (str.length < maxLen)', 'if ((hfEnabled ? [...str].length : str.length) < maxLen)')
        edited[name]=source
    name='src/core/net/AuthHandler.ts'
    edited[name]=_method(edited[name],'    private async readField(', 'let str =', 'this.wsc','line')
    name='src/core/GodMode.ts'
    edited[name]=_method(edited[name],'    private async readCommandLine()', 'while (true)', 'this.io.input.session','line')
    name='src/core/Mail.ts'
    source=edited[name]
    start=source.index('            do {\n                ch = await this.io.getkey();')
    end=source.index('            if (l.length === 0 && lines === 0)',start)
    original=source[start:end]
    hook='''            if (hfEnabled) {
                await hfRequest(this.io.input.session, 'line', async () => {
                    l = await hfReadMail(this.io.input.session, () => this.io.getkey(), ch => this.io.sw(ch));
                    if (l.length > 0) {
                        for (const row of hfRows(l)) {
                            msgLines.push(cleanStr("`.`%  " + row));
                            lines += 1;
                        }
                    }
                });
                if (l.length > 0) { l = 'nonempty'; continue; }
            } else {
'''+original+'''            }
'''
    edited[name]=source[:start]+hook+source[end:]
    name='src/core/Game.ts'
    edited[name]=_replace(edited[name],'    private async _showIntroArt(): Promise<void> {',
        '    private async _showIntroArt(): Promise<void> {\n        if (hfEnabled) return;')
    edited[name]=_replace(edited[name],'''        this.io.emitPrompt('instructions_continue', [{ key: '\\r', label: 'Continue' }]);
        await this.io.getkey();''', '''        if (!hfEnabled) {
            this.io.emitPrompt('instructions_continue', [{ key: '\\r', label: 'Continue' }]);
            await this.io.getkey();
        }''')
    name='door.ts'
    edited[name]=_replace(edited[name],'if (await ctx.io.detectRip(5000))', 'if (!hfEnabled && await ctx.io.detectRip(5000))')
    for name,source in edited.items():
        edited[name]="import { hfEnabled, hfRequest, hfLine, hfReadMail, hfRows } from '@lordts/util/HfBbs';\n"+source
    for name,source in edited.items():
        (root/name).write_text(source)
    (root/'src/util/HfBbs.ts').write_text(HELPER)
    (root/'src/HfBbs.ts').write_text("// SPDX-License-Identifier: GPL-3.0-only\n"
        "// SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)\nexport * from './util/HfBbs';\n")
