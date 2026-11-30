# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Native hook proofs; invoked by the standalone real-LORD acceptance."""
import json
import os
from pathlib import Path
import shutil
import subprocess

from . import lord_hook
from ..games.lord import NODE


def editor_script(editor,installation):
    files={'door':('src/door/DoorSession.ts','    async getstr('),
           'console':('src/core/net/ConsoleSession.ts','    async getstr('),
           'websocket':('src/core/net/WebSocketSession.ts','    async getstr('),
           'stdio':('src/igm/StdioIgmSession.ts','    async getstr('),
           'auth':('src/core/net/AuthHandler.ts','    private async readField('),
           'god':('src/core/GodMode.ts','    private async readCommandLine('),
           'mail':('src/core/Mail.ts',None)}
    path,header=files[editor]
    esbuild=(installation/'tree/node_modules/esbuild/lib/main.js').as_uri()
    return rf'''
import fs from 'node:fs';
import assert from 'node:assert/strict';
import {{transformSync}} from {json.dumps(esbuild)};
import hfHelpers from './src/HfBbs.ts';
const {{hfRequest,hfLine,hfReadMail,hfRows}}=hfHelpers;
const hfEnabled=true;
let source=fs.readFileSync({json.dumps(path)},'utf8');
const editor={json.dumps(editor)};
let method;
if(editor==='mail') {{
 const start=source.indexOf('        do {{\n            l = wrap;');
 const end=source.indexOf('        // Append sender record ID',start);
 method='async edit() {{ let l="",wrap="",ch="",t=0,lines=0; const msgLines=[]; const bs="",ws=""; '+source.slice(start,end)+' return msgLines; }}';
}} else {{
 const start=source.indexOf({json.dumps(header)});
 const next=source.indexOf('\n    }}',start)+6;
 method=source.slice(start,next).replace('private ','');
}}
const code=transformSync('class Editor {{'+method+'}}; Editor',{{loader:'ts',format:'esm'}}).code;
const Editor=eval(code);
let session={{}};
let keys=[...'Hello', '\r','Z'];
if(editor==='mail') keys=[...'Hello','\r','\r','Z'];
const read=()=>hfRequest(session,'key',async()=>{{assert.ok(keys.length);return keys.shift()}});
const e=new Editor();
if(['door','console','websocket','stdio'].includes(editor)) session=e;
Object.assign(e,{{session, wsc:{{getkey:read}}, input:{{session}}, _write:()=>{{}}, print:()=>{{}},write:()=>{{}},flush:()=>{{}},getkey:read,getKey:read,readRawKey:read,resetPaginationCounters:()=>{{}},renderCommandLine:async()=>{{}},commandHistory:[],attr:7,settings:{{}},player:{{}},storage:{{}}}});
if(editor==='auth') session=e.wsc;
e.io={{input:{{session}},getkey:read,sw:()=>{{}},sln:async()=>{{}},foreground:()=>{{}}}};
const util=fs.readFileSync('src/util/Util.ts','utf8');
const BadWords={{instance:{{filter:s=>s}}}};
const cleanStart=util.indexOf('export function cleanStr(');
const cleanEnd=util.indexOf('\n}}',cleanStart)+2;
const cleanStr=eval(transformSync(util.slice(cleanStart,cleanEnd).replace('export ','')+'; cleanStr',{{loader:'ts',format:'esm'}}).code);
const derps=['default'];const random=()=>0;
const resetBacktickAttr=()=>'';const DEFAULT_ATTR=7;
let value;
if(editor==='mail') value=await e.edit();
else if(editor==='auth') value=await e.readField(3);
else if(editor==='god') value=await e.readCommandLine();
else value=await e.getstr({{len:3,crlf:false}});
if(editor==='mail') assert.deepEqual(value,[cleanStr('`.`%  Hello'),cleanStr('`.`%  ')]);
else assert.equal(value,editor==='god'?'Hello':'Hel');
assert.equal(await read(),'Z');
assert.equal(keys.length,0);
console.log('EDITOR_OK');
'''


def run_helpers(root, installation, source):
    script = root/'helpers.mjs'
    script.write_text(source)
    result = subprocess.run([str(NODE), '--import',
        (installation/'tree/node_modules/tsx/dist/loader.mjs').as_uri(), str(script)],
        cwd=root, env={'PATH':'/usr/bin:/bin','HF_BBS_HOOK':'1','TSX_DISABLE_CACHE':'1',
                       'NODE_OPTIONS':'--no-deprecation'}, capture_output=True, timeout=20)
    assert result.returncode == 0, result.stderr.decode()
    return result.stdout.decode(), result.stderr.decode()


def check_all_pause_sites_have_one_outer_owner(patched,installation,site):
    path,read=lord_hook.PAUSES[site]
    source=(patched/path).read_text()
    assert read in source
    assert 'hfRequest' in source
    expression=read.replace('this.requireIo','io').replace('this.io','io').replace('this.session','session').replace('io.input.session','session')
    stdout,stderr=run_helpers(patched,installation,"import hfHelpers from './src/HfBbs.ts'; const {hfRequest}=hfHelpers;\nconst session={};const io={getkey:()=>hfRequest(session,'key',async()=> 'x')};\n"+expression+";\nawait io.getkey();\n")
    assert stderr.splitlines()==['HF_BBS pause','HF_BBS key']

def check_owner_nesting_retries_buffered_input_and_finally(patched,installation):
    stdout,stderr=run_helpers(patched,installation,"""
import hfHelpers from './src/HfBbs.ts'; const {hfRequest}=hfHelpers;
const s={};
for(const mode of ['line','pause']) {
 await hfRequest(s,mode,async()=>{
  for(let i=0;i<3;i++) await hfRequest(s,'key',async()=> 'x');
 });
}
try { await hfRequest(s,'line',async()=>{throw Error('EOF')}); } catch {}
await hfRequest(s,'key',async()=> 'k');
""")
    assert stderr.splitlines()==['HF_BBS line','HF_BBS pause','HF_BBS line','HF_BBS key']

def check_editor_helpers_consume_through_cr_and_release_owner(patched,installation,editor):
    stdout,stderr=run_helpers(patched,installation,editor_script(editor,installation))
    assert stderr.splitlines()==(['HF_BBS line']*(2 if editor=='mail' else 1)+['HF_BBS key'])
    assert 'EDITOR_OK' in stdout

def check_mail_wrap_preserves_whitespace_and_real_line_termination(patched,installation):
    stdout,stderr=run_helpers(patched,installation,r"""
import assert from 'node:assert/strict';
import hfHelpers from './src/HfBbs.ts'; const {hfRows,hfReadMail,hfRequest}=hfHelpers;
assert.deepEqual(hfRows('x'.repeat(75)),['x'.repeat(75)]);
assert.deepEqual(hfRows('x'.repeat(76)),['x'.repeat(75),'x']);
assert.deepEqual(hfRows('   '),['   ']);
assert.ok(hfRows('word '.repeat(40)).every(row=>row.length<=75));
assert.throws(()=>hfRows('x'.repeat(257)));
const s={};let keys=[...'Hello','\r','\r','Z'];
const read=()=>hfRequest(s,'key',async()=>keys.shift());
assert.equal(await hfReadMail(s,read,()=>{}),'Hello');
assert.equal(await hfReadMail(s,read,()=>{}),'');
assert.equal(await read(),'Z');
""")
    assert stderr.splitlines()==['HF_BBS line','HF_BBS line','HF_BBS key']

def check_more_checks_mail_before_pause_and_early_return_emits_no_pause(patched,installation):
    import json
    esbuild=(installation/'tree/node_modules/esbuild/lib/main.js').as_uri()
    stdout,stderr=run_helpers(patched,installation,r"""
import fs from 'node:fs';
import hfHelpers from './src/HfBbs.ts'; const {hfRequest}=hfHelpers;
import {transformSync} from ESBUILD;
const source=fs.readFileSync('src/core/io/Output.ts','utf8');
const start=source.indexOf('    async more():');
const end=source.indexOf('\n    }',start)+6;
const Output=eval(transformSync('class Output {'+source.slice(start,end)+'}; Output',{loader:'ts',format:'esm'}).code);
const session={attr:{value:7}};
const io={emitPrompt:()=>{},getkey:()=>hfRequest(session,'key',async()=> 'x')};
const output=new Output();
Object.assign(output,{session,requireIo:io,player:{put:()=>{}},mail:{checkMail:()=>hfRequest(session,'line',async()=> '')},user:{ansiSupported:false},settings:{},lw:async()=>{},sln:async()=>{}});
output.curlinenum=1;
await output.more();
output.curlinenum=2;
await output.more();
await io.getkey();
""".replace('ESBUILD',json.dumps(esbuild)))
    assert stderr.splitlines()==['HF_BBS line','HF_BBS line','HF_BBS pause','HF_BBS key']

def prove(installation, root):
    installation, root = Path(installation), Path(root)
    source = os.environ.get('HFMODEM_BBS_LORD_SOURCE')
    shutil.copytree(Path(source) if source else installation/'tree', root,
                    ignore=shutil.ignore_patterns('node_modules', '.git'))
    if source:
        lord_hook.apply(root)
    for site in range(len(lord_hook.PAUSES)):
        check_all_pause_sites_have_one_outer_owner(root, installation, site)
    check_owner_nesting_retries_buffered_input_and_finally(root, installation)
    for editor in ('door','console','websocket','stdio','auth','god','mail'):
        check_editor_helpers_consume_through_cr_and_release_owner(root, installation, editor)
    check_mail_wrap_preserves_whitespace_and_real_line_termination(root, installation)
    check_more_checks_mail_before_pause_and_early_return_emits_no_pause(root, installation)
    return 'passed'
