// SPDX-License-Identifier: AGPL-3.0-only
// SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
// Lossless unsigned-byte transport; restore every original raster cell.
export async function unpackRaster(value) {
 if(value.codec!=='zlib-u8-v1'||!['none','previous-row'].includes(value.predictor))throw Error('Unknown raster encoding');
 const compressed=Uint8Array.from(atob(value.data),c=>c.charCodeAt(0));
 const raw=new Uint8Array(await new Response(new Blob([compressed]).stream().pipeThrough(new DecompressionStream('deflate'))).arrayBuffer());
 const bins=value.bins;
 if(!Number.isInteger(bins)||bins<=0||raw.length!==value.bytes||raw.length%bins)throw Error('Invalid raster dimensions');
 if(value.predictor==='previous-row')for(let i=bins;i<raw.length;i++)raw[i]=(raw[i]+raw[i-bins])&255;
 return raw;
}
