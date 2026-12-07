// SPDX-License-Identifier: AGPL-3.0-only
// SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
import test from 'node:test';
import assert from 'node:assert/strict';
import {deflateSync} from 'node:zlib';
import {unpackRaster} from '../js/examples/raster-codec.mjs';

test('preceding-row prediction restores every unsigned byte including wraparound',async()=>{
 const original=Uint8Array.from([0,127,255,255,0,127,0,255,0]);
 const delta=original.map((v,i)=>i<3?v:(v-original[i-3])&255);
 const value={codec:'zlib-u8-v1',predictor:'previous-row',bins:3,bytes:original.length,data:deflateSync(delta).toString('base64')};
 assert.deepEqual(await unpackRaster(value),original);
 await assert.rejects(()=>unpackRaster({...value,bytes:10}),/dimensions/);
 await assert.rejects(()=>unpackRaster({...value,codec:'unknown'}),/encoding/);
});

test('unpredicted rasters preserve exact lengths and values',async()=>{
 const original=Uint8Array.from({length:256},(_,i)=>i);
 const value={codec:'zlib-u8-v1',predictor:'none',bins:16,bytes:256,data:deflateSync(original).toString('base64')};
 assert.deepEqual(await unpackRaster(value),original);
});
