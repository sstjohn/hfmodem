# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Responsive sheet pixels and the browser's hit/overlay coordinate contract."""
from html.parser import HTMLParser
import json
import os
from pathlib import Path
import shutil
import struct
import subprocess
import tempfile
import unittest
from unittest.mock import patch
import zlib

import numpy as np
from hfmodem.tests import hermetic
import logbook_pages as pages


class Elements(HTMLParser):
    def __init__(self, text):
        super().__init__()
        self.elements = []
        self.feed(text)

    def handle_starttag(self, tag, attrs):
        self.elements.append((tag, dict(attrs)))


def rows_fixture():
    # Unsorted, with a missing recording, multiple wraps and a short final line.
    return [dict(id=str(i), startedUtc=f'2026-11-{day:02}T00:00:00Z',
                 inspectorHref=f'/contact/{i}/', peer='A&B, "C"', mode='VARA',
                 previewHref=f'/strip-{i}.png' if count else None,
                 trace='.'*count+'|' + '.'*count)
            for i, (day, count) in enumerate([(3, 741), (1, 332), (2, 0), (2, 17)])]


def png_indices(path):
    raw=path.read_bytes()
    width,height=struct.unpack('>II',raw[16:24])
    chunks=[];offset=8
    while offset<len(raw):
        size=struct.unpack('>I',raw[offset:offset+4])[0]
        if raw[offset+4:offset+8]==b'IDAT':
            chunks.append(raw[offset+8:offset+8+size])
        offset+=size+12
    scanlines=np.frombuffer(zlib.decompress(b''.join(chunks)),dtype=np.uint8).reshape(height,width+1)
    assert not scanlines[:,0].any()  # The spectrum writer uses unfiltered palette rows.
    return scanlines[:,1:]


class MobileSheetTests(unittest.TestCase):
    def test_both_layouts_preserve_every_cell_in_order_and_exact_bounds(self):
        rows=rows_fixture()
        for width in (pages.SHEET_WIDTH,pages.SHEET_NARROW_WIDTH):
            layout=pages.sheet_layout(rows,width)
            self.assertEqual(list(dict.fromkeys(i for i,*_ in layout)),[1,3,0])
            previous={}
            for index,x,line,first,count in layout:
                self.assertEqual(first,previous.get(index,0))
                previous[index]=first+count
                self.assertGreater(count,0)
                self.assertGreaterEqual(x,0)
                self.assertLessEqual(x+count,width)
            self.assertEqual(previous,{i:pages.cells(r) for i,r in enumerate(rows) if r['previewHref']})
            geometry=pages.sheet_geometry(rows,width)
            self.assertEqual(geometry['height'],layout[-1][2]*pages.SHEET_PITCH+24)
            self.assertEqual(len(geometry['areas']),len(layout))
        self.assertEqual(pages.sheet_layout(rows,pages.SHEET_NARROW_WIDTH),
                         [(1,0,0,0,332),(3,0,1,0,17),(0,21,1,0,315),
                          (0,0,2,315,336),(0,0,3,651,90)])
        self.assertEqual(pages.contact_sheet([]),'')
        self.assertEqual(pages.contact_sheet([rows[2]]),'')

    def test_picture_metadata_and_pngs_share_geometry_and_original_pixels(self):
        rows=rows_fixture();entries=[dict(row,admit=True) for row in rows]
        strips={row['id']:np.tile((np.arange(pages.cells(row))%255+1).astype(np.uint8),(24,1)) for row in rows}
        with tempfile.TemporaryDirectory() as tmp:
            output=Path(tmp)
            with patch.object(pages.catalogue,'chronological',side_effect=lambda e:e), \
                 patch.object(pages.catalogue,'admissible',return_value=True), \
                 patch.object(pages,'public_rows',return_value=rows), \
                 patch.object(pages,'manifest_for',return_value={}), \
                 patch.object(pages.exchange,'spectrum',side_effect=lambda e,m:strips[e['id']]):
                pages.write_spectra(output,entries)
            tags=dict(Elements(pages.contact_sheet(rows)).elements)
            self.assertEqual(tags['source']['media'],'(max-width: 600px)')
            self.assertEqual(tags['source']['srcset'],'/logbook-sheet-narrow.png')
            for tag,name in [('img','logbook-sheet.png'),('source','logbook-sheet-narrow.png')]:
                attrs=tags[tag];geometry=json.loads(attrs['data-layout']);image=png_indices(output/name)
                self.assertEqual(image.shape,(int(attrs['height']),int(attrs['width'])))
                self.assertEqual(image.shape,(geometry['height'],geometry['width']))
                self.assertTrue(geometry['areas'][0][-1].endswith('A&B, "C" · VARA'))
                expected=np.zeros_like(image)
                for i,x,line,first,count in pages.sheet_layout(rows,geometry['width']):
                    expected[line*27:line*27+24,x:x+count]=strips[rows[i]['id']][:,first:first+count]
                np.testing.assert_array_equal(image,expected)

    @unittest.skipUnless(shutil.which('node'),'Node is required for browser coordinate tests')
    def test_hit_mapping_and_selection_boxes_at_phone_and_desktop_scales(self):
        module=(pages.ROOT/'site/js/logbook/sheet.mjs').as_uri()
        geometries=[pages.sheet_geometry(rows_fixture(),width) for width in (1104,336)]
        script='''import assert from 'node:assert/strict';
import {sheetAreaAt,sheetMarks} from MODULE;
for(const layout of LAYOUTS)for(const renderedWidth of [339,354,394,1180]){
 const scale=renderedWidth/layout.width,rect={left:18,top:272,width:renderedWidth,height:layout.height*scale};
 const hit=(x,y)=>sheetAreaAt(layout,rect,18+x*scale,272+y*scale);
 for(const area of layout.areas){
  const [x,line,width,href]=area;
  assert.deepEqual(hit(x+width/2,line*layout.pitch+12),area);
  const box=sheetMarks(layout,href).find(b=>Math.abs(b.top-line*layout.pitch/layout.height*100)<1e-8);
  assert.ok(box);
  assert.ok(Math.abs(box.left-x/layout.width*100)<1e-8);
  assert.ok(Math.abs(box.width-width/layout.width*100)<1e-8);
  assert.ok(Math.abs(box.height-24/layout.height*100)<1e-8);
 }
 assert.equal(hit(-1,12),undefined);assert.equal(hit(layout.width,12),undefined);
 assert.equal(hit(1,-1),undefined);assert.equal(hit(1,layout.height+1),undefined);
 assert.equal(hit(1,25),undefined); // Inter-line gutter is not a contact.
 assert.equal(hit(333,12),undefined); // Four-cell gap after the first contact.
 const last=layout.areas.at(-1);
 assert.equal(hit(last[0]+last[2]+1,last[1]*27+12),undefined);
}
'''.replace('MODULE',json.dumps(module)).replace('LAYOUTS',json.dumps(geometries))
        with tempfile.TemporaryDirectory() as tmp:
            target=Path(tmp)/'mapping.mjs';target.write_text(script)
            command=[shutil.which('node'),str(target)]
            hermetic.guard.admit(command,os.environ,exact=True)
            result=subprocess.run(command,capture_output=True,text=True)
        self.assertEqual(result.returncode,0,result.stderr)
