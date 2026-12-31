# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Static contact pages reuse the reviewed replay and its one recording clock."""
import gzip
import math
from datetime import datetime, timedelta, timezone
import hashlib
import html
import json
import re
import shutil
from pathlib import Path
from urllib.parse import urljoin
import logbook_catalogue as catalogue
import logbook_config as config
import logbook_spectra as spectra
import recorded_exchange as exchange

ROOT = catalogue.ROOT


def escape(value):
    return html.escape(str(value), quote=True)


def shell(entry, manifest):
    base = f"/examples/{entry['replay']}/" if entry.get('replay') else './'
    return exchange.render(entry, manifest, replay_base=base)


def banner(entry, manifest):
    """The whole contact at a glance, on the time axis the inspector below shares."""
    strip = ''
    if (manifest.get('waterfall') or manifest.get('spectrum_strip')) and exchange.staged(entry):
        width = math.ceil(manifest['duration_s'] / exchange.TRACE_CELL_S)
        url = spectra.spectrum_url(entry, manifest)
        detail = f' data-spectrum-url="{escape(url)}"' if url else ''
        strip = (f'<img src="spectrum.png" alt="Signal across the contact" '
                 f'width="{width}" height="{exchange.SPECTRUM_ROWS}"{detail}>')
    return ('<figure class="contact-band">'+strip+exchange.trace_svg(exchange.trace(entry,manifest))+
            '<figcaption>Whole contact'+(' · spectrum 0–3 kHz' if strip else '')+' · upper rail: W9SSJ keyed · lower rail: heard</figcaption></figure>')


def build_entries(output, write_page, entries=None):
    entries = catalogue.chronological(entries if entries is not None else catalogue.load()['entries'])
    included = {e['id'] for e in entries if catalogue.admissible(e)}
    for previous in (output/'examples/logbook').glob('*/'):
        if previous.name not in included:
            shutil.rmtree(previous)
    rows = []
    for entry in entries:
        if not catalogue.admissible(entry):
            continue
        manifest = manifest_for(entry)
        target = output / 'examples/logbook' / entry['id']
        if target.exists():
            shutil.rmtree(target)
        target.mkdir(parents=True, exist_ok=True)
        if entry.get('replay'):
            source=exchange.staged(entry)
            if source and source != ROOT/'site/examples'/entry['replay']:
                shutil.copytree(source, output/'examples'/entry['replay'], dirs_exist_ok=True)
        if not entry.get('replay'):
            source = exchange.staged(entry)
            if source:
                shutil.copytree(source, target, dirs_exist_ok=True)
                exchange.dump(target/'manifest.json', manifest)
            else:
                exchange.dump(target/'manifest.json', manifest)
                exchange.dump(target/'events.json', [])
        supplement = content_html(entry,target) if entry.get('content') else ''
        text = exchange.render(entry, manifest,
            replay_base=f"/examples/{entry['replay']}/" if entry.get('replay') else './',
            supplement=supplement, banner=banner(entry, manifest))
        write_page(target/'index.html',text,'../../../')
        rows.append(catalogue.public_entry(entry,manifest))
    (output/'logbook.json').write_text(json.dumps(public_rows(entries),separators=(',',':'))+'\n')
    return rows

PAGE_SIZE = 24
FACETS = {'mode': 'Mode', 'band': 'Band', 'activity': 'Activity'}


def public_rows(entries=None):
    rows=[]
    for e in catalogue.chronological(entries if entries is not None else catalogue.load()['entries']):
        if catalogue.admissible(e):
            manifest=manifest_for(e)
            row=catalogue.public_entry(e,manifest)
            source=next((s for s in [manifest['recording'],*manifest.get('sources',[])] if s.get('url')),manifest['recording'])
            row['audio']=(f"/examples/{e['replay']}/"+source['url'].removeprefix('./')) if e.get('replay') else manifest['recording'].get('url')
            row['audioKind']=source['kind'] if e.get('replay') else ('remote witness' if 'witness' in e.get('source_recording',{}).get('path','') else 'rig rx')
            row['previewHref']=f"/examples/logbook/{e['id']}/spectrum.png" if (manifest.get('waterfall') or manifest.get('spectrum_strip')) and exchange.staged(e) else None
            row['frames'],row['verified']=exchange.frames(e)
            row['renderState']='decoded' if manifest.get('render_state')=='decoded' else ''
            row['trace']=exchange.trace(e,manifest)
            rows.append(row)
    return rows


def slug(value):
    return re.sub(r'[^a-z0-9]+', '-', value.lower()).strip('-')


def facet(name, title, rows):
    options = sorted({r[name] for r in rows})
    return f'<details><summary>{title}</summary><div class="facet-options">'+''.join(
        f'<label><input type="checkbox" name="{name}" value="{escape(v)}">{escape(v)}</label>' for v in options)+'</div></details>'


GLYPHS = {'PACTOR-1':'○','PACTOR-3':'●','PACTOR-4':'◉','VARA':'■','ARDOP':'▲','ARDOP Burst':'△','Data2G':'▼','Mercury':'◇','Aether HF':'□','Sabir':'◆','Voice':'×'}
MODEMS = ('PACTOR', 'VARA', 'ARDOP', 'Data2G', 'Mercury', 'Aether HF', 'Sabir')
SHAPES = {'PACTOR-1':'<circle class="point" r="3"/>',
          'PACTOR-3':'<circle class="point solid" r="3"/>',
          'PACTOR-4':'<circle class="point" r="3.5"/><circle class="point solid" r="1.5"/>',
          'VARA':'<rect class="point solid" x="-3" y="-3" width="6" height="6"/>',
          'ARDOP':'<path class="point solid" d="M0 -3 L3 3 H-3 Z"/>',
          'ARDOP Burst':'<path class="point" d="M0 -3 L3 3 H-3 Z"/>',
          'Data2G':'<path class="point solid" d="M0 3 L3 -3 H-3 Z"/>',
          'Mercury':'<path class="point" d="M0 -4 L4 0 L0 4 L-4 0 Z"/>',
          'Aether HF':'<rect class="point" x="-3" y="-3" width="6" height="6"/>',
          'Sabir':'<path class="point solid" d="M0 -4 L4 0 L0 4 L-4 0 Z"/>',
          'Voice':'<path class="point" d="M-3 -3 L3 3 M-3 3 L3 -3"/>'}


def overview(rows):
    """The overview figures show only the modem families."""
    return [row for row in rows if row['mode'].startswith(MODEMS)]


def epoch(row):
    return datetime.fromisoformat(row['startedUtc'].replace('Z','+00:00')).timestamp()


def wavelength(band):
    return int(band.split()[0])


def compact_outcome(value):
    """Short ledger values; the original cells retain the full accessible text."""
    value = re.sub(r'(\d+) (?:messages? )?sent', r'↑\1', value)
    value = re.sub(r'(\d+) (?:messages? )?received', r'↓\1', value)
    for full, short in (
        ('destination receipt confirmed', 'receipt✓'), (' · gateway receipt', '✓'),
        ('link closed', 'closed'), ('link dropped', 'dropped'), ('no mail moved', 'no mail'),
        ('VARA chat', 'chat'), ('text both ways', 'text↑↓'),
        ('text received', 'text↓'), ('our text acknowledged', 'text↑'),
    ):
        value = value.replace(full, short)
    return value.replace(' · ', ' ')


def row_html(row):
    frequency = f'{row["dialHz"]/1000:.3f}' if row.get('dialHz') else '—'
    seconds = round(row['durationSeconds'])
    strip = f'<img class="strip" src="{row["previewHref"]}" width="{cells(row)}" height="{exchange.SPECTRUM_ROWS}" loading="lazy" alt="">' if row.get('previewHref') else ''
    evidence = ' · '.join(filter(None, [f'{seconds//60}:{seconds%60:02d}' if seconds else '', row['renderState'], f'{row["verified"]} verified' if row.get('verified') else '']))
    coordinates = f'<span class="ledger-coordinates" aria-hidden="true"><span>{escape(row["startedUtc"][:10])} {escape(row["startedUtc"][11:19])}</span><span>{escape(row["band"])}</span></span>'
    tuning = f'<span class="ledger-tuning" aria-hidden="true"><span>{frequency}</span><span>{escape(row["mode"])}</span><span>{escape(compact_outcome(row["outcome"]))}</span></span>'
    return f'''<tr class="ledger-row" role="row" data-entry="{escape(row['id'])}"><td role="cell" data-label="Date UTC" class="numeric"><time datetime="{row['startedUtc']}">{escape(row['startedUtc'][:10])}<br>{escape(row['startedUtc'][11:19])}</time></td><td role="cell" data-label="Band">{escape(row['band'])}</td><td role="cell" data-label="Dial kHz" class="numeric">{frequency}</td><td role="cell" data-label="Mode"><span class="glyph" aria-hidden="true">{GLYPHS[row['mode']]}</span>{escape(row['mode'])}</td><th role="rowheader" scope="row"><a href="{row['inspectorHref']}" aria-label="Open {escape(row['peer'])}, {escape(row['mode'])}, {escape(row['startedUtc'])}"><span class="ledger-peer">{escape(row['peer'])}</span></a>{coordinates}{tuning}</th><td role="cell" data-label="Outcome">{escape(row['outcome'])}</td><td role="cell" data-label="Evidence" class="evidence">{evidence}{strip}{exchange.trace_svg(row['trace'])}</td></tr>'''


def contact_field(rows):
    """Exact UTC positions; pack marks within categorical bands without hiding contacts."""
    rows=overview(rows)
    if not rows:
        return ''
    start,end=min(map(epoch,rows)),max(map(epoch,rows))
    bands=sorted({row['band'] for row in rows},key=wavelength)
    placed={band:[] for band in bands};positions={}
    offsets=[0]+[i*step for i in range(1,len(rows)+1) for step in (8,-8)]
    for row in sorted(rows,key=lambda row:(row['startedUtc'],row['id'])):
        x=80+970*(epoch(row)-start)/max(1,end-start)
        y=next(y for y in offsets if all(abs(x-a)>=8 or abs(y-b)>=8 for a,b in placed[row['band']]))
        placed[row['band']].append((x,y));positions[row['id']]=(x,y)
    centres={};height=12
    for band in bands:
        extent=max(16,max(abs(y) for x,y in placed[band]))+12
        centres[band]=height+extent;height+=extent*2
    marks=[]
    for row in rows:
        x,offset=positions[row['id']];y=centres[row['band']]+offset
        name=f"{row['startedUtc']} · {row['peer']} · {row['mode']} · {(row['dialHz'] or 0)/1000:.3f} kHz"
        marks.append(f'<a href="{row["inspectorHref"]}" tabindex="-1" data-x="{x:.2f}" data-y="{y:.2f}" aria-label="{escape(name)}"><title>{escape(name)}</title><g transform="translate({x:.2f} {y:.2f})"><circle class="hit" r="22"/>{SHAPES[row["mode"]]}</g></a>')
    axis=[f'<line x1="75" x2="1070" y1="{centres[band]}" y2="{centres[band]}"/><text x="0" y="{centres[band]}">{band}</text>' for band in bands]
    day=datetime.fromtimestamp(start,timezone.utc).replace(hour=0,minute=0,second=0)
    while day.timestamp()<=end:
        x=80+970*(day.timestamp()-start)/max(1,end-start)
        if x>=80:
            month=day.day==1
            axis.append(f'<line class="{"month" if month else "day"}" x1="{x:.2f}" x2="{x:.2f}" y1="{12 if month else height}" y2="{height+(10 if month else 5)}"/>')
            if month:
                axis.append(f'<text x="{x+5:.2f}" y="{height+26}">{day.strftime("%b")}</text>')
        day+=timedelta(days=1)
    for moment,anchor in ((start,'end'),(end,'start')):
        x=80+970*(moment-start)/max(1,end-start)+(-6 if anchor=='end' else 6)
        axis.append(f'<text class="edge" x="{x:.2f}" y="12" text-anchor="{anchor}">{datetime.fromtimestamp(moment,timezone.utc).strftime("%b %d")}</text>')
    return '<figure class="contact-field"><figcaption id="field-caption">UTC × band · '+' · '.join(f'{GLYPHS[m]} {m}' for m in GLYPHS if m.startswith(MODEMS) and any(r['mode']==m for r in rows))+'</figcaption><a href="/#ledger">All contact data</a><div class="field-scroll"><svg id="contact-field" viewBox="0 0 1100 '+str(height+34)+'" role="group" tabindex="0" aria-label="Every recorded contact, UTC by band" aria-describedby="field-caption field-keys field-selected" aria-details="ledger"><g class="field-axis">'+''.join(axis)+'</g>'+''.join(marks)+'</svg></div><p class="field-touch">Swipe chart for later contacts</p><p id="field-keys">Arrow keys: contact · Enter: open</p><output id="field-selected" role="status" aria-live="polite" aria-atomic="true"></output></figure>'


SHEET_WIDTH, SHEET_NARROW_WIDTH, SHEET_PITCH, SHEET_GAP = 1104, 336, 27, 4


def cells(row):
    return len(row['trace'])//2


def sheet_layout(rows, sheet_width=SHEET_WIDTH):
    """Recorded contacts set like lines of type, oldest first: (row index, x, line, first cell, width)."""
    x=line=0;segments=[]
    for index,row in sorted(enumerate(rows),key=lambda item:(item[1]['startedUtc'],item[1]['id'])):
        if not row.get('previewHref'):
            continue
        first=0
        while first<cells(row):
            if sheet_width-x<8:
                x=0;line+=1
            width=min(cells(row)-first,sheet_width-x)
            segments.append((index,x,line,first,width));first+=width;x+=width
        x+=SHEET_GAP
    return segments


def sheet_geometry(rows, sheet_width=SHEET_WIDTH):
    segments=sheet_layout(rows, sheet_width)
    return dict(width=sheet_width,
                height=segments[-1][2]*SHEET_PITCH+exchange.SPECTRUM_ROWS if segments else 0,
                pitch=SHEET_PITCH, strip=exchange.SPECTRUM_ROWS,
                areas=[[x,line,width,rows[index]['inspectorHref'],
                        rows[index]['startedUtc'][:16].replace('T',' ')+' · '+rows[index]['peer']+' · '+rows[index]['mode']]
                       for index,x,line,first,width in segments])


def contact_sheet(rows):
    layout=sheet_geometry(rows)
    if not layout['areas']:
        return ''
    narrow=sheet_geometry(rows, SHEET_NARROW_WIDTH)
    recorded=len({index for index,*_ in sheet_layout(rows)})
    data=lambda geometry: escape(json.dumps(geometry,separators=(',',':')))
    return (f'<figure class="sheet"><div class="plate"><picture>'
            f'<source media="(max-width: 600px)" srcset="/logbook-sheet-narrow.png" width="{narrow["width"]}" height="{narrow["height"]}" data-layout="{data(narrow)}">'
            f'<img id="contact-sheet" src="/logbook-sheet.png" width="{layout["width"]}" height="{layout["height"]}" data-layout="{data(layout)}" '
            f'alt="Spectrograms of {recorded} recorded contacts, oldest first, set end to end like lines of text."></picture></div>'
            '<figcaption><output id="sheet-selected"></output></figcaption></figure>')


def write_spectra(output, entries=None):
    """Each recorded contact's strip, and the sheet that sets them all end to end."""
    import numpy
    entries=[e for e in catalogue.chronological(entries if entries is not None else catalogue.load()['entries']) if catalogue.admissible(e)]
    rows=public_rows(entries);strips={}
    for index,(entry,row) in enumerate(zip(entries,rows)):
        if row['previewHref']:
            strips[index]=exchange.spectrum(entry,manifest_for(entry))
            (output/row['previewHref'].strip('/')).write_bytes(exchange.png(strips[index]))
    for sheet_width, name in ((SHEET_WIDTH,'logbook-sheet.png'),(SHEET_NARROW_WIDTH,'logbook-sheet-narrow.png')):
        segments=sheet_layout(rows, sheet_width)
        if segments:
            sheet=numpy.zeros((segments[-1][2]*SHEET_PITCH+exchange.SPECTRUM_ROWS,sheet_width),numpy.uint8)
            for index,x,line,first,width in segments:
                sheet[line*SHEET_PITCH:line*SHEET_PITCH+exchange.SPECTRUM_ROWS,x:x+width]=strips[index][:,first:first+width]
            (output/name).write_bytes(exchange.png(sheet))


def readout(rows):
    moments=[datetime.fromtimestamp(pick(map(epoch,rows)),timezone.utc).strftime('%b %d') for pick in (min,max)]
    facts=[f"{len(rows)} contacts",f"{len({r['peer'] for r in rows})} stations",f"{len({r['mode'] for r in rows})} modes",f"{len({r['band'] for r in rows})} bands",
           f"{sum(r['frames'] for r in rows):,} frames observed",f"{sum(r['verified'] for r in rows):,} CRC-verified",' – '.join(moments)]
    return '<p class="readout">'+' <span class="readout-divider" aria-hidden="true">·</span> '.join(f'<span>{fact}</span>' for fact in facts)+'</p>'


def hour_dial(rows):
    """Time of day against band: quarter-hour sectors, one mark per contact, stacked outward."""
    rows=overview(rows)
    bands=sorted({row['band'] for row in rows},key=wavelength,reverse=True)
    stacks={band:[[] for _ in range(96)] for band in bands}
    for row in sorted(rows,key=lambda row:(row['startedUtc'],row['id'])):
        stacks[row['band']][int(epoch(row)%86400//900)].append(row)
    base={};radius=30
    for band in bands:
        base[band]=radius;radius+=max(map(len,stacks[band]))*5+12
    size=2*(radius+26);centre=size/2
    def at(r,sector):
        angle=math.tau*sector/96
        return centre+r*math.sin(angle),centre-r*math.cos(angle)
    quiet=min(range(96),key=lambda sector:(sum(len(stacks[band][(sector+d)%96]) for band in bands for d in (-2,-1,0,1,2)),sector))
    parts=[f'<circle class="ring" cx="{centre}" cy="{centre}" r="{base[band]}"/>' for band in bands]
    for hour in range(24):
        major=hour%6==0
        (x1,y1),(x2,y2)=at(radius,hour*4),at(radius+(8 if major else 4),hour*4)
        parts.append(f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}"/>')
        if major:
            x,y=at(radius+18,hour*4)
            parts.append(f'<text x="{x:.1f}" y="{y+4:.1f}" text-anchor="middle">{hour:02d}</text>')
    for band in bands:
        for sector,stack in enumerate(stacks[band]):
            for depth,row in enumerate(stack):
                x,y=at(base[band]+7+depth*5,sector+.5)
                parts.append(f'<g transform="translate({x:.1f} {y:.1f}) scale(.6)">{SHAPES[row["mode"]]}</g>')
        x,y=at(base[band]+2,quiet+.5)
        parts.append(f'<text class="band" x="{x:.1f}" y="{y+4:.1f}" text-anchor="middle">{wavelength(band)}</text>')
    parts.append(f'<text x="{centre}" y="{centre+4}" text-anchor="middle">UTC</text>')
    busiest={band:max(range(24),key=lambda hour:sum(len(stacks[band][hour*4+q]) for q in range(4))) for band in bands}
    summary='Contacts by UTC hour and band. Busiest hour: '+', '.join(f'{band} {busiest[band]:02d} UTC' for band in bands)+'.'
    return (f'<figure class="dial"><svg viewBox="0 0 {size} {size}" role="img" aria-label="{escape(summary)}">'+''.join(parts)+'</svg>'
            '</figure>')


def dial_rulers(rows):
    """Where on each band the station worked: one stem per dial frequency."""
    rows=[row for row in overview(rows) if row.get('dialHz')]
    bands=sorted({row['band'] for row in rows},key=wavelength,reverse=True)
    counts={}
    for row in rows:
        counts[row['band'],row['dialHz']]=counts.get((row['band'],row['dialHz']),0)+1
    most=max(counts.values());parts=[]
    for index,band in enumerate(bands):
        used=sorted(hz for name,hz in counts if name==band);y=56+index*78
        low,high=used[0]//10000*10000,-(-used[-1]//10000)*10000
        if low==used[0]:low-=10000
        if high==used[-1]:high+=10000
        place=lambda hz:70+440*(hz-low)/(high-low)
        parts.append(f'<text class="band" x="0" y="{y}">{band}</text><line x1="70" x2="510" y1="{y}" y2="{y}"/>')
        parts+= [f'<line x1="{place(hz):.1f}" x2="{place(hz):.1f}" y1="{y}" y2="{y+4}"/>' for hz in range(low,high+1,10000)]
        parts+= [f'<line class="stem" x1="{place(hz):.1f}" x2="{place(hz):.1f}" y1="{y}" y2="{y-6-42*math.sqrt(counts[band,hz]/most):.1f}"/>' for hz in used]
        parts.append(f'<text x="70" y="{y+17}">{low/1e6:.3f}</text><text x="510" y="{y+17}" text-anchor="end">{high/1e6:.3f}</text>')
    listing='; '.join(f'{band}: '+', '.join(f'{hz/1000:.1f}' for name,hz in sorted(counts) if name==band) for band in bands)
    return (f'<figure class="rulers"><svg viewBox="0 0 520 {len(bands)*78+4}" role="img" aria-label="Dial frequencies used, kHz. {escape(listing)}">'+''.join(parts)+'</svg>'
            '</figure>')


def index_page_url(prefix, number):
    if number == 1:
        return prefix
    # The old eighth index remains a permanent forward after voice retirement.
    if prefix == '/' and number >= 8:
        return f'/logbook/continued/page/{number}/'
    return ('/logbook/' if prefix == '/' else prefix)+f'page/{number}/'


def home(template, rows, all_rows=None, *, facet_name='', facet_value='', page=1, prefix='/'):
    all_rows = rows if all_rows is None else all_rows
    pages = max(1, (len(rows)+PAGE_SIZE-1)//PAGE_SIZE)
    page = max(1, min(page, pages))
    subset = rows[(page-1)*PAGE_SIZE:page*PAGE_SIZE]
    controls = '<form class="ledger-filters" id="ledger-filters" hidden>'+''.join(facet(key,title,all_rows) for key,title in FACETS.items())+'''<div class="peer-filter"><label for="peer">Peer callsign / SSID</label><input id="peer" name="peer" type="search" placeholder="Search callsign"><label class="base-peer"><input name="base" type="checkbox">Group base calls</label></div><label>Order <select name="sort"><option value="newest">Date, newest first</option><option value="oldest">Date, oldest first</option></select></label><button type="reset">Clear</button></form>'''
    static_links = '<nav class="static-facets" aria-label="Browse contacts without filters"><a href="/">All contacts</a>'+''.join(f'<a href="/logbook/{key}/{slug(v)}/">{escape(v)}</a>' for key in FACETS for v in sorted({r[key] for r in all_rows}))+'</nav>'
    pagination = '<nav class="ledger-pages" aria-label="Contact pages">'+''.join(
        f'<a href="{index_page_url(prefix,n)}"'+(' aria-current="page"' if n==page else '')+f'>{n}</a>' for n in range(1,pages+1))+'</nav>'
    count=f"{len(rows)} recorded contacts · {len({r['peer'] for r in rows})} stations"
    body=contact_sheet(all_rows)+'<div class="station">'+dial_rulers(all_rows)+hour_dial(all_rows)+'</div>'+readout(all_rows)+contact_field(all_rows)+'<details class="filter-group"><summary>Filter contacts</summary>'+controls+'</details>'+f'<div class="filter-state"><p id="filter-count" role="status" aria-live="polite">{count}</p><p id="filter-labels">'+(f'{escape(facet_name)}: {escape(facet_value)}' if facet_name else 'All contacts')+'</p></div><p class="trace-key">Evidence · 1 px = 1 s · spectrum 0–3 kHz · upper rail: W9SSJ keyed · lower rail: heard <i class="v"></i>verified <i class="c"></i>control <i class="f"></i>CRC mismatch <i class="s"></i>candidate</p><div id="ledger" class="ledger-scroll" role="region" aria-label="Station logbook table" tabindex="0"><table class="ledger-table" role="table"><caption>W9SSJ · recorded contacts · UTC</caption><thead role="rowgroup"><tr role="row">'+''.join(f'<th role="columnheader" scope="col">{label}</th>' for label in ['Date UTC','Band','Dial kHz','Mode','Peer','Outcome','Evidence'])+'</tr></thead><tbody id="ledger-rows" role="rowgroup">'+''.join(map(row_html,subset))+'</tbody></table></div><p class="ledger-empty" id="ledger-empty" hidden>No contacts match these filters. Use Clear to see all contacts.</p>'+pagination+static_links+'<p class="ledger-count"><a href="/examples/logbook/#data-loss">Recording coverage</a> · <a href="/examples/">More recordings and observations</a></p>'+(ROOT/'site/tools/home-fragments.html').read_text()
    text=template.replace('<!--ledger-->',body)
    text=text.replace('class="wrap ledger"',f'class="wrap ledger" data-facet="{escape(facet_name)}" data-value="{escape(facet_value)}" data-page="{page}"')
    canonical=index_page_url(prefix,page)
    structured={'@context':'https://schema.org','@type':'CollectionPage','name':'W9SSJ station logbook','url':'https://hfmodem.ssj.lol'+canonical,'description':'Recorded station contacts with audio and inspectable exchanges.'}
    return text.replace('</head>','<script type="application/ld+json">'+json.dumps(structured)+'</script></head>')


def build_indexes(output, write_page, rows):
    if (output/'logbook').exists():
        shutil.rmtree(output/'logbook')
    template = (ROOT/'site/index.html').read_text()
    variants=[('', '', rows, '/')]
    for key in FACETS:
        for value in sorted({r[key] for r in rows}):
            variants.append((key,value,[r for r in rows if r[key]==value],f'/logbook/{key}/{slug(value)}/'))
    for key,value,records,prefix in variants:
        for number in range(1,max(1,(len(records)+PAGE_SIZE-1)//PAGE_SIZE)+1):
            if not key and number==1:
                continue
            route=index_page_url(prefix,number).strip('/')+'/index.html'
            target=output/route;target.parent.mkdir(parents=True,exist_ok=True)
            write_page(target,home(template,records,rows,facet_name=key,facet_value=value,page=number,prefix=prefix),'../'*(len(Path(route).parts)-1))


def metadata():
    rows = public_rows()
    result = {
        'about/index.html': ('About hfmodem · HF modes and recorded results', 'HF data modes, recorded contacts and measured results from the W9SSJ station.'),
        'start/index.html': ('Start with hfmodem · setup and operation', 'Install hfmodem, set up a station, exchange Winlink and RadioPost mail and find the operator guides.'),
    }
    for row in rows:
        started = row['startedUtc'].replace('T', ' ').removesuffix('Z')
        detail = (f"Recorded {row['mode']} contact with {row['peer']}: listen, inspect the true bytes and follow the exchange."
                  if row['audio'] or row['previewHref'] or row['frames'] else
                  f"{row['mode']} contact with {row['peer']} on {row['band']}. View the W9SSJ station logbook's session facts and mail outcome.")
        result[f"examples/logbook/{row['id']}/index.html"] = (f"W9SSJ ↔ {row['peer']} · {row['mode']} · {started} UTC", detail)
    variants=[('',rows,'logbook/')]
    for key in FACETS:
        for value in sorted({r[key] for r in rows}):
            variants.append((value,[r for r in rows if r[key]==value],f'logbook/{key}/{slug(value)}/'))
    for value,records,prefix in variants:
        for number in range(1,max(1,(len(records)+PAGE_SIZE-1)//PAGE_SIZE)+1):
            if not value and number==1:
                continue
            route=index_page_url('/'+prefix if value else '/',number).strip('/')+'/index.html'
            title=f'{value+" contacts" if value else "Contacts"} · W9SSJ station logbook'+(f' · {number}' if number>1 else '')
            result[route]=(title,f'Recorded {value+" " if value else ""}contacts from W9SSJ. Listen to the exchange and inspect its content and outcome.')
    return result


def manifest_for(entry):
    if entry.get('replay'):
        manifest=exchange.manifest_for(entry)
        expected='PACTOR' if entry['mode'].startswith('PACTOR-') else entry['mode']
        if (manifest['call']!=entry['peer'] or manifest['caller']!=entry['local']
                or manifest['started_utc']!=entry['started_utc'] or manifest['protocol']!=expected
                or entry['band']!=f"{manifest['session']['band_m']} m"):
            raise ValueError('Replay contact identity, mode, UTC or band changed')
        allowed={asset['path'] for asset in entry['assets']}
        for source in [manifest['recording'],*manifest.get('sources',[])]:
            if source.get('url') and 'site'+urljoin(f"/examples/{entry['replay']}/",source['url']) not in allowed:
                raise ValueError('Replay audio is not a selected bound asset')
        return manifest
    return exchange.manifest_for(entry)


def escaped_bytes(data):
    return ''.join(chr(b) if 32<=b<=126 and b!=92 else '\\\\' if b==92 else '\\r' if b==13 else '\\n\n' if b==10 else f'\\x{b:02x}' for b in data)


def content_html(entry, target):
    if not any(catalogue.asset_path(item) is not None for item in entry.get('content', [])):
        return ''
    parts=['<section class="application-content" id="application-content"><h2>Application content · true bytes</h2>']
    parts.append('<p>Complete received objects and decoder packet bytes are separate layers. Downloads retain every original byte, including CR/LF and 8-bit values. Text below uses explicit escapes; repeats in the packet traffic are not extra messages.</p>')
    for item in entry.get('content',[]):
        source=catalogue.asset_path(item)
        if source is None:
            continue
        raw=source.read_bytes()
        if len(raw)!=item['bytes'] or hashlib.sha256(raw).hexdigest()!=item['sha256']:
            raise ValueError('Original application object changed')
        if item['name'].endswith('.b2f'):
            header,separator,body=raw.partition(b'\r\n\r\n')
            size=re.search(rb'(?im)^Body: (\d+)',header)
            if not separator or not size or int(size[1])!=len(body):
                raise ValueError('Incomplete B2F object body')
        dest=target/'content'/item['name'];dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(source,dest)
        parts.append(f'<details><summary>{escape(item["name"])} · {len(raw)} bytes · complete received object</summary><p><a href="content/{escape(item["name"])}" download>Download original bytes</a></p><p class="metadata">SHA-256 {item["sha256"]}</p><h3>Escaped text</h3><pre tabindex="0">{escape(escaped_bytes(raw))}</pre><h3>Hex bytes</h3><pre tabindex="0">{escape(" ".join(f"{b:02x}" for b in raw))}</pre></details>')
    parts.append('</section>')
    return ''.join(parts)


def inventory(output):
    data=catalogue.load();rows=public_rows(data['entries'])
    diagnostics={}
    for entry in data['entries']:
        if catalogue.admissible(entry):
            manifest=manifest_for(entry)
            diagnostics[entry['id']]=dict(renderState=manifest.get('render_state', ''),
                                          renderGaps=exchange.gaps(entry,manifest))
    files=[p for p in output.rglob('*') if p.is_file() and p.name!='logbook-build.json']
    if any(p.is_symlink() for p in output.rglob('*')):
        raise ValueError('Site output must contain regular files, without symlinks')
    total=sum(p.stat().st_size for p in files)
    startup=['index.html','style.css','navigation.css','logbook.css','release-notice.css','accessibility.css','js/accessibility.mjs','favicon.svg','logbook.json','js/logbook/home.mjs','js/logbook/sheet.mjs','js/logbook/filters.mjs','js/demo/public-qsos.mjs','js/logbook/reviewed.mjs','js/secret-desk.mjs']
    startup_bytes=sum(len(gzip.compress((output/p).read_bytes(),mtime=0)) for p in startup)
    audio = {a['path']: a['bytes'] for e in catalogue.chronological(data['entries']) if catalogue.admissible(e) for a in e['assets'] if a.get('store')=='audio'}
    report=dict(files=len(files)+1,bytes=total,home_compressed_bytes=startup_bytes,
        audio_base=config.audio_url(''), external_audio_bytes=sum(audio.values()),
        rendering={mode:{state:sum(r['mode']==mode and diagnostics[r['id']]['renderState']==state for r in rows)
                         for state in sorted({d['renderState'] for d in diagnostics.values()})}
                   for mode in sorted({r['mode'] for r in rows})},
        existing_audio_bytes=sum(p.stat().st_size for p in files if p.suffix in ('.flac','.mp3','.opus','.wav')),
        entries=[dict(id=e['id'],mode=e['mode'],audio_bytes=e['audio_bytes'],reused_replay_bytes=sum(p.stat().st_size for p in (output/'examples'/e['replay']).rglob('*') if p.is_file()) if e.get('replay') else 0,
                      **diagnostics[e['id']],
                      added_bytes=sum(p.stat().st_size for p in (output/'examples/logbook'/e['id']).rglob('*') if p.is_file())) for e in catalogue.chronological(data['entries']) if catalogue.admissible(e)],
        held=[dict(peer=e['peer'],mode=e['mode'],reason=e['reason']) for e in data['entries'] if e['decision']=='hold'])
    target=output/'logbook-build.json'
    for _ in range(5):
        size=total+len((json.dumps(report,indent=2)+'\n').encode())
        if size==report['bytes']:
            break
        report['bytes']=size
    target.write_text(json.dumps(report,indent=2)+'\n')
    return report
