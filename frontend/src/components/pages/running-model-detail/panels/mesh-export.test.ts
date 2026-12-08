import assert from 'node:assert/strict';
import test from 'node:test';
import { strFromU8, unzipSync } from 'fflate';
import { exportMesh } from './mesh-export';

const png = Uint8Array.from(
  Buffer.from(
    'iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+/l0sAAAAASUVORK5CYII=',
    'base64'
  )
);

function meshGlb({ textured = false, mirrored = false } = {}) {
  const buffer = new Uint8Array(68 + (textured ? png.length : 0));
  const bytes = new DataView(buffer.buffer);
  const positions = [0, 0, 0, 1, 0, 0, 0, 1, 0];
  const uv = [0.125, 0.25, 0.5, 0.25, 0.5, 0.75];
  positions.forEach((value, i) => bytes.setFloat32(4 * i, value, true));
  uv.forEach((value, i) => bytes.setFloat32(36 + 4 * i, value, true));
  [0, 1, 2].forEach((value, i) => bytes.setUint16(60 + 2 * i, value, true));
  if (textured) buffer.set(png, 68);

  const document = {
    asset: { version: '2.0' },
    scene: 0,
    scenes: [{ nodes: [0] }],
    nodes: [
      {
        mesh: 0,
        ...(mirrored ? { translation: [2, 3, 4], scale: [-2, 3, 4] } : {}),
      },
    ],
    meshes: [
      {
        primitives: [
          {
            attributes: textured ? { POSITION: 0, TEXCOORD_0: 1 } : { POSITION: 0 },
            indices: 2,
            ...(textured ? { material: 0 } : {}),
          },
        ],
      },
    ],
    buffers: [{ byteLength: buffer.length }],
    bufferViews: [
      { buffer: 0, byteOffset: 0, byteLength: 36 },
      { buffer: 0, byteOffset: 36, byteLength: 24 },
      { buffer: 0, byteOffset: 60, byteLength: 6 },
      ...(textured ? [{ buffer: 0, byteOffset: 68, byteLength: png.length }] : []),
    ],
    accessors: [
      {
        bufferView: 0,
        componentType: 5126,
        count: 3,
        type: 'VEC3',
        min: [0, 0, 0],
        max: [1, 1, 0],
      },
      { bufferView: 1, componentType: 5126, count: 3, type: 'VEC2' },
      { bufferView: 2, componentType: 5123, count: 3, type: 'SCALAR' },
    ],
    ...(textured
      ? {
          materials: [
            {
              pbrMetallicRoughness: {
                baseColorTexture: { index: 0 },
                metallicRoughnessTexture: { index: 1 },
              },
            },
          ],
          textures: [{ source: 0 }, { source: 1 }],
          images: Array.from({ length: 2 }, () => ({ bufferView: 3, mimeType: 'image/png' })),
        }
      : {}),
  };

  const json = new TextEncoder().encode(JSON.stringify(document));
  const jsonSize = Math.ceil(json.length / 4) * 4;
  const bufferSize = Math.ceil(buffer.length / 4) * 4;
  const glb = new Uint8Array(28 + jsonSize + bufferSize);
  const header = new DataView(glb.buffer);
  header.setUint32(0, 0x46546c67, true);
  header.setUint32(4, 2, true);
  header.setUint32(8, glb.byteLength, true);
  header.setUint32(12, jsonSize, true);
  header.setUint32(16, 0x4e4f534a, true);
  glb.fill(0x20, 20, 20 + jsonSize);
  glb.set(json, 20);
  header.setUint32(20 + jsonSize, bufferSize, true);
  header.setUint32(24 + jsonSize, 0x004e4942, true);
  glb.set(buffer, 28 + jsonSize);
  return new Blob([glb], { type: 'model/gltf-binary' });
}

test('exports an untextured OBJ with transformed vertices and preserved front face', async () => {
  const result = await exportMesh(meshGlb({ mirrored: true }), 'obj');
  assert.equal(result.filename, 'mesh.obj');
  const obj = await result.blob.text();
  assert.match(obj, /^v 2 3 4\nv 0 3 4\nv 2 6 4$/m);
  assert.match(obj, /^f 1 3 2$/m);
  assert.doesNotMatch(obj, /mtllib|usemtl/);
});

test('archives an OBJ with MTL and the original embedded PNG, using OBJ UV orientation', async () => {
  const result = await exportMesh(meshGlb({ textured: true }), 'obj');
  assert.equal(result.filename, 'mesh-obj.zip');
  const files = unzipSync(new Uint8Array(await result.blob.arrayBuffer()));
  assert.deepEqual(Object.keys(files).sort(), [
    'base-color-0.png',
    'mesh.mtl',
    'mesh.obj',
    'metallic-roughness-1.png',
  ]);
  assert.deepEqual(files['base-color-0.png'], png);
  assert.deepEqual(files['metallic-roughness-1.png'], png);
  const obj = strFromU8(files['mesh.obj']);
  assert.match(obj, /^mtllib mesh.mtl\n/);
  assert.match(obj, /^usemtl material_0$/m);
  assert.match(obj, /^vt 0\.125 0\.75$/m);
  assert.match(obj, /^vt 0\.5 0\.25$/m);
  assert.match(
    strFromU8(files['mesh.mtl']),
    /^newmtl material_0\nKd 1 1 1\nd 1\nmap_Kd base-color-0\.png\n$/
  );
});

test('exports a standalone binary FBX for geometry without textures', async () => {
  const result = await exportMesh(meshGlb(), 'fbx');
  assert.equal(result.filename, 'mesh.fbx');
  const bytes = Buffer.from(await result.blob.arrayBuffer());
  assert.equal(bytes.subarray(0, 18).toString(), 'Kaydara FBX Binary');
  assert.ok(!bytes.includes(Buffer.from(png)));
});

test('embeds the original color texture in FBX and bundles both PBR maps', async () => {
  const result = await exportMesh(meshGlb({ textured: true }), 'fbx');
  assert.equal(result.filename, 'mesh-fbx.zip');
  const files = unzipSync(new Uint8Array(await result.blob.arrayBuffer()));
  assert.deepEqual(Object.keys(files).sort(), [
    'base-color-0.png',
    'mesh.fbx',
    'metallic-roughness-1.png',
  ]);
  const fbx = Buffer.from(files['mesh.fbx']);
  assert.equal(fbx.subarray(0, 18).toString(), 'Kaydara FBX Binary');
  assert.ok(fbx.includes(Buffer.from(png)));
  assert.deepEqual(files['base-color-0.png'], png);
  assert.deepEqual(files['metallic-roughness-1.png'], png);
});

test('exports binary STL with transformed geometry, outward normals and no textures', async () => {
  const result = await exportMesh(meshGlb({ textured: true, mirrored: true }), 'stl');
  assert.equal(result.filename, 'mesh.stl');
  assert.equal(result.blob.type, 'model/stl');
  const view = new DataView(await result.blob.arrayBuffer());
  assert.equal(view.byteLength, 84 + 50);
  assert.equal(view.getUint32(80, true), 1);
  const triangle = Array.from({ length: 12 }, (_, i) => view.getFloat32(84 + i * 4, true));
  assert.deepEqual(
    triangle.map((value) => value || 0),
    [0, 0, 1, 2, 3, 4, 2, 6, 4, 0, 3, 4]
  );
  assert.equal(view.getUint16(132, true), 0);
});
