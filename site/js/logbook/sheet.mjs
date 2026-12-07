// SPDX-License-Identifier: AGPL-3.0-only
// SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
// Use the displayed picture's geometry, including its last (partial) line.
export function sheetAreaAt(layout,rect,clientX,clientY){
 const x=(clientX-rect.left)*layout.width/rect.width,y=(clientY-rect.top)*layout.height/rect.height;
 if(x<0||x>=layout.width||y<0||y>=layout.height||y%layout.pitch>=layout.strip)return;
 const line=Math.floor(y/layout.pitch);
 return layout.areas.find(([left,row,width])=>row===line&&x>=left&&x<left+width);
}
export function sheetMarks(layout,href){
 return layout.areas.filter(area=>area[3]===href).map(([left,row,width])=>({
  left:left/layout.width*100,top:row*layout.pitch/layout.height*100,
  width:width/layout.width*100,height:layout.strip/layout.height*100
 }));
}
