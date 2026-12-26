// SPDX-License-Identifier: AGPL-3.0-only
// SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
/* Parser-backed command previews only. No execution endpoint. */
const el=id=>document.getElementById(id);
const safe=s=>String(s??'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const quote=s=>/^[A-Za-z0-9_@%+=:,./-]+$/.test(s)?s:"'"+s.replace(/'/g,"'\"'\"'")+"'";
let schema,selected,values={};
let appearance;try{appearance=JSON.parse(localStorage.getItem('hfmodem-desk-v2'))?.theme}catch{}
document.documentElement.dataset.theme=appearance||'light';
function themeLabel(){el('tools-theme').textContent=document.documentElement.dataset.theme==='dark'?'Light':'Dark'}
themeLabel();el('tools-theme').onclick=()=>{document.documentElement.dataset.theme=document.documentElement.dataset.theme==='dark'?'light':'dark';themeLabel()};
const opened=new Set();
const stacked=matchMedia('(max-width:700px)');
function list(){
 const term=el('command-search').value.trim().toLowerCase();
 const found=schema.commands.filter(c=>`${c.id} ${c.description}`.toLowerCase().includes(term));
 HFAccessibility.render(el('commands'),[...new Set(found.map(c=>c.section))].map(section=>{
  const held=found.filter(c=>c.section===section);
  return `<details class="command-group" data-part="${safe(section)}" ${term||opened.has(section)?'open':''}><summary>${safe(section)} <span class="dim">${held.length}</span></summary>${held.map(c=>`<button class="small" type="button" data-command="${safe(c.id)}" aria-pressed="${c.id===selected?.id}"><b>${safe(c.id)}</b><span>${safe(c.description)}</span></button>`).join('')}</details>`;
 }).join('')||'<p class="dim">No command matches.</p>');
 el('commands').querySelectorAll('summary').forEach(s=>s.onclick=()=>{const group=s.parentElement;if(!el('command-search').value.trim())opened[group.open?'delete':'add'](group.dataset.part)});
 el('commands').querySelectorAll('button').forEach(b=>b.onclick=()=>{choose(b.dataset.command);if(stacked.matches){el('command-title').focus({preventScroll:true});document.querySelector('.tools-form').scrollIntoView()}});
}
function choose(id){selected=schema.commands.find(c=>c.id===id);opened.add(selected.section);values={};el('option-search').value='';el('copy-status').textContent='';el('command-title').textContent='console '+id;el('command-description').textContent=selected.description;const groups=[...new Set(selected.fields.map(f=>f.group))];
 el('arguments').innerHTML=groups.map(group=>`<fieldset class="argument-group"><legend>${safe(group)}</legend>${selected.fields.filter(f=>f.group===group).map(f=>{
  const enabled=f.required||f.dest==='dry_run', key='arg-'+f.key;
  values[f.key]={enabled,value:f.required?'':f.default,flag:f.flags[0]};
  const flagOnly=f.nargs===0, many=['+','*'].includes(f.nargs)||typeof f.nargs==='number'&&f.nargs>1||f.action==='_AppendAction';
  const numericRange=!many&&f.type==='int'&&f.choices?.length>20&&f.choices.every((v,i)=>Number.isInteger(v)&&(!i||v===f.choices[i-1]+1));
  let input='';
  if(flagOnly&&f.action==='BooleanOptionalAction')input=`<select class="argument-value" id="${key}" ${enabled?'':'disabled'}>${f.flags.map(flag=>`<option>${safe(flag)}</option>`).join('')}</select>`;
  else if(!flagOnly&&numericRange)input=`<input class="argument-value" id="${key}" type="number" min="${f.choices[0]}" max="${f.choices.at(-1)}" step="1" ${enabled?'':'disabled'} value="${safe(f.required?'':f.default??'')}" placeholder="${f.choices[0]}–${f.choices.at(-1)}">`;
  else if(!flagOnly&&f.choices&&many)input=`<fieldset class="argument-value argument-choices" id="${key}" ${enabled?'':'disabled'}><legend>${safe(f.flags[0]||f.dest)} values</legend>${f.choices.map(choice=>`<label><input type="checkbox" value="${safe(choice)}" ${!f.required&&Array.isArray(f.default)&&f.default.includes(choice)?'checked':''}>${safe(choice)}</label>`).join('')}</fieldset>`;
  else if(!flagOnly&&f.choices)input=`<select class="argument-value" id="${key}" ${many?'multiple size="4"':''} ${enabled?'':'disabled'}>${many?'':'<option value="">Choose…</option>'}${f.choices.map(choice=>`<option value="${safe(choice)}" ${!f.required&&String(choice)===String(f.default)?'selected':''}>${safe(choice)}</option>`).join('')}</select>`;
  else if(!flagOnly){const val=f.required?'':Array.isArray(f.default)?f.default.join('\n'):f.default??'';input=many?`<textarea class="argument-value" id="${key}" ${enabled?'':'disabled'} placeholder="One argument per line">${safe(val)}</textarea>`:`<input class="argument-value" id="${key}" ${enabled?'':'disabled'} value="${safe(val)}" placeholder="${safe(f.metavar||f.type)}">`}
  return `<div class="argument-row" data-field="${safe(f.key)}" data-search="${safe((f.flags.join(' ')+' '+f.dest+' '+(f.help??'')).toLowerCase())}"><div class="argument-top"><input type="checkbox" id="use-${f.key}" ${enabled?'checked':''} ${f.required?'disabled':''}><label for="use-${f.key}">${safe(f.flags.length?f.flags.join(' / '):f.dest)}${f.required?' · required':''}</label></div><small class="argument-help" id="help-${f.key}">${safe((f.help??'').replaceAll('%(default)s',JSON.stringify(f.default)))}</small>${input}<p class="field-error" id="error-${f.key}"></p>${!flagOnly?`<small class="dim">${f.action==='_AppendAction'?'Repeatable · ':''}Default: ${safe(JSON.stringify(f.default))}</small>`:''}</div>`
 }).join('')}</fieldset>`).join('');
 selected.fields.forEach(f=>{el('use-'+f.key).onchange=e=>{values[f.key].enabled=e.target.checked;const input=el('arg-'+f.key);if(input)input.disabled=!e.target.checked;update()};const input=el('arg-'+f.key);el('use-'+f.key).setAttribute('aria-describedby','help-'+f.key+' error-'+f.key);if(input){input.setAttribute('aria-label',f.flags[0]||f.dest);input.setAttribute('aria-describedby','help-'+f.key+' error-'+f.key);input.oninput=update;input.onchange=update}});list();update();
}
function read(f){const input=el('arg-'+f.key);if(!input)return [];if(f.action==='BooleanOptionalAction'){values[f.key].flag=input.value;return []}if(input.tagName==='FIELDSET')return [...input.querySelectorAll('input:checked')].map(o=>o.value);if(input.multiple)return [...input.selectedOptions].map(o=>o.value);if(f.action==='_AppendAction'||['+','*'].includes(f.nargs)||typeof f.nargs==='number'&&f.nargs>1)return input.value.split('\n').map(x=>x.trim()).filter(Boolean);return input.value===''?[]:[input.value]}
function update(){const argv=[...selected.argv],errors=[];const active=new Set();
 for(const f of selected.fields){const input=el('arg-'+f.key),toggle=el('use-'+f.key);input?.removeAttribute('aria-invalid');toggle.removeAttribute('aria-invalid');el('error-'+f.key).textContent='';const errorStart=errors.length;if(!values[f.key].enabled)continue;active.add(f.key);const args=read(f);if(f.nargs!==0){const min=f.action==='_AppendAction'?1:typeof f.nargs==='number'?f.nargs:f.nargs==='*'||f.nargs==='?'?0:1;if(args.length<min||typeof f.nargs==='number'&&args.length!==f.nargs)errors.push(`${f.flags[0]||f.dest}: provide ${min} value(s)`);if(args.some(v=>['int','float','seconds'].includes(f.type)&&(!Number.isFinite(Number(v))||f.type==='int'&&!/^[+-]?\d+$/.test(v))))errors.push(`${f.flags[0]||f.dest}: needs ${f.type} values`);}
  if(f.choices&&args.some(v=>!f.choices.some(c=>String(c)===v)))errors.push(`${f.flags[0]||f.dest}: choose an allowed value`);
  if(errors.length>errorStart){if(input)input.setAttribute('aria-invalid','true');toggle.setAttribute('aria-invalid','true');el('error-'+f.key).textContent=errors.slice(errorStart).join(' · ');}
  if(!f.flags.length)argv.push(...args);else if(f.nargs===0)argv.push(values[f.key].flag);else if(f.action==='_AppendAction')args.forEach(v=>argv.push(f.flags[0]+'='+v));else if(f.nargs===null||f.nargs===1||f.nargs==='?'){if(args.length)argv.push(f.flags[0]+'='+args[0]);else if(f.nargs==='?')argv.push(f.flags[0]);}else argv.push(f.flags[0],...args);
 }
 for(const g of selected.exclusive){const used=g.fields.filter(f=>active.has(f));if(used.length>1)errors.push(`Choose one of: ${g.fields.map(key=>selected.fields.find(f=>f.key===key)).map(f=>f.flags[0]||f.dest).join(', ')}`);if(g.required&&!used.length)errors.push(`Choose one of: ${g.fields.map(key=>selected.fields.find(f=>f.key===key)).map(f=>f.flags[0]||f.dest).join(', ')}`)}
 if(active.has('execute')&&active.has('dry_run'))errors.push('Choose execute or dry-run.');
 el('command-preview').value=argv.map(quote).join(' ');el('copy-command').disabled=errors.length>0;el('validation').textContent=errors.length?errors.join(' · '):active.has('execute')?'Execution requested in this command. This page does not run it.':'Parser structure complete. This page does not run the command.';
}
el('option-search').oninput=()=>{const term=el('option-search').value.toLowerCase();document.querySelectorAll('.argument-row').forEach(row=>row.hidden=!row.dataset.search.includes(term));document.querySelectorAll('.argument-group').forEach(group=>group.hidden=![...group.querySelectorAll('.argument-row')].some(row=>!row.hidden))};
el('command-search').oninput=list;el('arguments').onsubmit=e=>e.preventDefault();el('copy-command').onclick=async()=>{try{await navigator.clipboard.writeText(el('command-preview').value);el('copy-status').textContent='Copied. No command was executed.'}catch{el('command-preview').focus();el('command-preview').select();el('copy-status').textContent='Select and copy the command above.'}};
fetch('console-schema.json').then(r=>{if(!r.ok)throw Error('Metadata unavailable');return r.json()}).then(data=>{schema=data;el('schema-info').textContent=`${data.commands.length} commands · hfmodem ${data.revision}`;el('omitted').textContent='Not yet generated here: '+data.omitted.join(', ')+'.';choose('pactor fly')}).catch(error=>{el('command-title').textContent='Could not load console metadata';el('command-description').textContent=error.message});
