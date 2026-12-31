// SPDX-License-Identifier: AGPL-3.0-only
// SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
export function compactOutcome(value){
 return value.replace(/(\d+) (?:messages? )?sent/g,'↑$1').replace(/(\d+) (?:messages? )?received/g,'↓$1')
  .replaceAll('destination receipt confirmed','receipt✓').replaceAll(' · gateway receipt','✓')
  .replaceAll('link closed','closed').replaceAll('link dropped','dropped').replaceAll('no mail moved','no mail')
  .replaceAll('VARA chat','chat').replaceAll('text both ways','text↑↓').replaceAll('text received','text↓').replaceAll('our text acknowledged','text↑')
  .replaceAll(' · ',' ');
}

export function evidenceLabel(record){
 const seconds=Math.round(record.durationSeconds);
 return [seconds?`${Math.floor(seconds/60)}:${String(seconds%60).padStart(2,'0')}`:'',record.renderState==='decoded'?'decoded':'',record.verified?`${record.verified} verified`:''].filter(Boolean).join(' · ');
}
