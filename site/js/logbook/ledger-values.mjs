// SPDX-License-Identifier: AGPL-3.0-only
// SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
export function compactOutcome(value){
 return value.replace(/(\d+) sent/g,'↑$1').replace(/(\d+) received/g,'↓$1')
  .replaceAll('destination receipt confirmed','receipt✓')
  .replaceAll('link closed','closed').replaceAll('link dropped','dropped').replaceAll('No mail moved','no mail')
  .replaceAll('VARA chat','chat').replaceAll('remote text received','rx✓').replaceAll('peer ARQ receipt','arq✓')
  .replaceAll(' · ',' ');
}

export function evidenceLabel(record){
 const seconds=Math.round(record.durationSeconds);
 return [seconds?`${Math.floor(seconds/60)}:${String(seconds%60).padStart(2,'0')}`:'',record.renderState==='decoded'?'decoded':'',record.verified?`${record.verified} verified`:''].filter(Boolean).join(' · ');
}
