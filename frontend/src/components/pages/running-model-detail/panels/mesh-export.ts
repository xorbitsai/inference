import { strToU8, zip, type AsyncZippable } from 'fflate';
import {
  BufferAttribute,
  BufferGeometry,
  Group,
  Matrix3,
  Mesh,
  MeshStandardMaterial,
  Texture,
  Vector2,
  type InstancedMesh,
  type SkinnedMesh,
} from 'three';
import { OBJExporter } from 'three/addons/exporters/OBJExporter.js';
import { STLExporter } from 'three/addons/exporters/STLExporter.js';
import { GLTFLoader, type GLTFParser } from 'three/addons/loaders/GLTFLoader.js';

export type MeshDownloadFormat = 'obj' | 'stl' | 'fbx';

interface TextureReference {
  index: number;
  texCoord?: number;
  extensions?: {
    KHR_texture_transform?: {
      offset?: [number, number];
      scale?: [number, number];
      rotation?: number;
      texCoord?: number;
    };
  };
}

interface PbrMaterial {
  baseColorFactor?: [number, number, number, number];
  baseColorTexture?: TextureReference;
  metallicRoughnessTexture?: TextureReference;
  metallicFactor?: number;
  roughnessFactor?: number;
}

interface TextureImage {
  bufferView?: number;
  mimeType?: string;
  uri?: string;
}

interface GltfDescription {
  buffers?: { uri?: string }[];
  materials?: { pbrMetallicRoughness?: PbrMaterial }[];
  textures?: { source?: number }[];
  images?: TextureImage[];
}

function exportGeometry(mesh: Mesh, format: MeshDownloadFormat, color?: PbrMaterial) {
  const geometry = new BufferGeometry();
  const position = mesh.geometry.getAttribute('position');
  const normal = mesh.geometry.getAttribute('normal');
  const index = mesh.geometry.getIndex();
  const count = index?.count ?? position.count;
  if (!count || count % 3 !== 0) {
    throw new Error('The mesh must contain triangles');
  }
  geometry.setAttribute('position', position);
  geometry.setIndex(index);

  if (mesh.matrixWorld.determinant() < 0) {
    // GLTFLoader leaves reflected nodes to the renderer to orient.
    const winding = new Uint32Array(count);
    for (let i = 0; i < count; i += 3) {
      winding[i] = index?.getX(i) ?? i;
      winding[i + 1] = index?.getX(i + 2) ?? i + 2;
      winding[i + 2] = index?.getX(i + 1) ?? i + 1;
    }
    geometry.setIndex(new BufferAttribute(winding, 1));
  }

  if (format !== 'stl') {
    if (normal) geometry.setAttribute('normal', normal);
    const texture = color?.baseColorTexture;
    const transform = texture?.extensions?.KHR_texture_transform;
    const channel = transform?.texCoord ?? texture?.texCoord ?? 0;
    const uv = mesh.geometry.getAttribute(channel === 0 ? 'uv' : `uv${channel}`);
    if (texture && !uv) {
      throw new Error('The mesh texture is missing its UV coordinates');
    }
    if (uv) {
      const coordinates = new Float32Array(2 * uv.count);
      const [offsetU, offsetV] = transform?.offset ?? [0, 0];
      const [scaleU, scaleV] = transform?.scale ?? [1, 1];
      const matrix = new Matrix3().setUvTransform(
        offsetU,
        offsetV,
        scaleU,
        scaleV,
        transform?.rotation ?? 0,
        0,
        0
      );
      const point = new Vector2();
      for (let i = 0; i < uv.count; i++) {
        point.set(uv.getX(i), uv.getY(i)).applyMatrix3(matrix);
        coordinates[2 * i] = point.x;
        // glTF uses an upper-left texture origin. OBJ and FBX use a lower-left origin.
        coordinates[2 * i + 1] = 1 - point.y;
      }
      geometry.setAttribute('uv', new BufferAttribute(coordinates, 2));
    }
  }

  return geometry;
}

async function embeddedPng(parser: GLTFParser, image: TextureImage) {
  let data: ArrayBuffer;
  let mimeType = image.mimeType;
  if (image.bufferView !== undefined) {
    data = await parser.getDependency('bufferView', image.bufferView);
  } else if (image.uri?.startsWith('data:image/')) {
    const embedded = await (await fetch(image.uri)).blob();
    data = await embedded.arrayBuffer();
    mimeType = embedded.type;
  } else {
    throw new Error('The mesh must contain its base color texture');
  }

  const signature = new DataView(data);
  if (
    signature.byteLength >= 8 &&
    signature.getUint32(0) === 0x89504e47 &&
    signature.getUint32(4) === 0x0d0a1a0a
  ) {
    return new Uint8Array(data);
  }

  const bitmap = await createImageBitmap(new Blob([data], { type: mimeType }));
  try {
    const canvas = document.createElement('canvas');
    canvas.width = bitmap.width;
    canvas.height = bitmap.height;
    const context = canvas.getContext('2d');
    if (!context) throw new Error('The base color texture could not be converted to PNG');
    context.drawImage(bitmap, 0, 0);
    const png = await new Promise<Blob>((resolve, reject) => {
      canvas.toBlob((value) => {
        if (value) resolve(value);
        else reject(new Error('The base color texture could not be converted to PNG'));
      }, 'image/png');
    });
    return new Uint8Array(await png.arrayBuffer());
  } finally {
    bitmap.close();
  }
}

type TextureFiles = Map<string, Uint8Array<ArrayBuffer>>;

async function collectTexture(
  parser: GLTFParser,
  files: TextureFiles,
  role: string,
  reference?: TextureReference
) {
  if (!reference) return;
  const description = parser.json as GltfDescription;
  const source = description.textures?.[reference.index]?.source;
  const image = source === undefined ? undefined : description.images?.[source];
  if (!image) throw new Error(`The mesh is missing its ${role} texture`);
  const filename = `${role}-${source}.png`;
  if (!files.has(filename)) files.set(filename, await embeddedPng(parser, image));
  return filename;
}

async function zipMesh(filename: string, files: AsyncZippable, textures: TextureFiles) {
  for (const [name, bytes] of textures) files[name] = [bytes, { level: 0 }];
  const archive = await new Promise<Uint8Array<ArrayBuffer>>((resolve, reject) => {
    zip(files, { level: 3 }, (error, output) => {
      if (error) reject(error);
      else resolve(output);
    });
  });
  return { blob: new Blob([archive], { type: 'application/zip' }), filename };
}

async function exportFbx(
  scene: Group,
  colors: Map<string, PbrMaterial | undefined>,
  baseColors: Map<string, string>,
  textures: TextureFiles
) {
  const { FBXExporter } = await import('@comfyorg/fbx-exporter-three');
  for (const object of scene.children) {
    const { material } = object as Mesh<BufferGeometry, MeshStandardMaterial>;
    const properties = colors.get(material.name);
    if (properties) {
      const [r, g, b, alpha] = properties.baseColorFactor ?? [1, 1, 1, 1];
      material.color.setRGB(r, g, b);
      material.opacity = alpha;
      material.metalness = properties.metallicFactor ?? 1;
      material.roughness = properties.roughnessFactor ?? 1;
    }
    const filename = baseColors.get(material.name);
    if (filename) {
      material.map = new Texture();
      material.map.name = filename.slice(0, -4);
      // exportGeometry has already converted the source UVs to FBX orientation.
      material.map.flipY = true;
    }
  }

  const exporter = new FBXExporter().register(({ textures: plannedTextures }) => {
    for (const entry of plannedTextures.textures.values()) {
      entry.imageBytes = textures.get(entry.fileName) ?? null;
    }
  });
  // Inject the original PNG bytes via the export plan instead of re-encoding them.
  const bytes = exporter.parseSync(scene, {
    embedTextures: false,
    includeAnimations: false,
    axisUp: 'Y',
    axisForward: '-Z',
    unitScale: 100,
  });
  if (!textures.size) {
    return {
      blob: new Blob([new Uint8Array(bytes)], { type: 'application/octet-stream' }),
      filename: 'mesh.fbx',
    };
  }
  return zipMesh('mesh-fbx.zip', { 'mesh.fbx': [bytes, { level: 0 }] }, textures);
}

export async function exportMesh(
  blob: Blob,
  format: MeshDownloadFormat
): Promise<{ blob: Blob; filename: string }> {
  const loader = new GLTFLoader().register((parser) => ({
    name: 'XinferenceMeshExport',
    beforeRoot: async () => {
      const { buffers } = parser.json as GltfDescription;
      if (buffers?.some(({ uri }) => uri && !uri.startsWith('data:'))) {
        throw new Error('The mesh must contain its own geometry');
      }
    },
    // Read geometry with Three.js without decoding materials or loading images.
    loadMaterial: async (index) => {
      const placeholder = new MeshStandardMaterial();
      placeholder.userData.materialIndex = index;
      return placeholder;
    },
  }));
  const { scene, parser } = await loader.parseAsync(await blob.arrayBuffer(), '');
  const description = parser.json as GltfDescription;
  const exportScene = new Group();
  const colors = new Map<string, PbrMaterial | undefined>();
  scene.updateMatrixWorld(true);
  scene.traverse((node) => {
    const mesh = node as Mesh;
    if (!mesh.isMesh) return;
    if ((mesh as InstancedMesh).isInstancedMesh || (mesh as SkinnedMesh).isSkinnedMesh) {
      throw new Error('Only static triangle meshes can be exported');
    }
    const material = Array.isArray(mesh.material) ? mesh.material[0] : mesh.material;
    const index = material.userData.materialIndex as number | undefined;
    const color =
      index === undefined ? undefined : description.materials?.[index]?.pbrMetallicRoughness;
    const name = index === undefined ? 'material_default' : `material_${index}`;
    colors.set(name, color);
    const output = new Mesh(exportGeometry(mesh, format, color), material);
    output.name = mesh.name;
    output.matrix.copy(mesh.matrixWorld);
    output.matrixAutoUpdate = false;
    output.material.name = name;
    exportScene.add(output);
  });
  if (!exportScene.children.length) throw new Error('The mesh contains no triangles');
  exportScene.updateMatrixWorld(true);

  if (format === 'stl') {
    const bytes = new STLExporter().parse(exportScene, { binary: true });
    return { blob: new Blob([bytes], { type: 'model/stl' }), filename: 'mesh.stl' };
  }

  const textures: TextureFiles = new Map();
  const baseColors = new Map<string, string>();
  for (const [name, color] of colors) {
    const base = await collectTexture(parser, textures, 'base-color', color?.baseColorTexture);
    if (base) baseColors.set(name, base);
    await collectTexture(parser, textures, 'metallic-roughness', color?.metallicRoughnessTexture);
  }
  if (format === 'fbx') return exportFbx(exportScene, colors, baseColors, textures);

  if (!textures.size) {
    exportScene.traverse((node) => {
      const mesh = node as Mesh<BufferGeometry, MeshStandardMaterial>;
      if (mesh.isMesh) mesh.material.name = '';
    });
    const obj = new OBJExporter().parse(exportScene);
    return { blob: new Blob([obj], { type: 'model/obj' }), filename: 'mesh.obj' };
  }

  const materials: string[] = [];
  for (const [name, color] of colors) {
    const [r, g, b, alpha] = color?.baseColorFactor ?? [1, 1, 1, 1];
    const lines = [`newmtl ${name}`, `Kd ${r} ${g} ${b}`, `d ${alpha}`];
    const filename = baseColors.get(name);
    if (filename) lines.push(`map_Kd ${filename}`);
    materials.push(lines.join('\n'));
  }
  return zipMesh(
    'mesh-obj.zip',
    {
      'mesh.obj': strToU8(`mtllib mesh.mtl\n${new OBJExporter().parse(exportScene)}`),
      'mesh.mtl': strToU8(materials.join('\n\n') + '\n'),
    },
    textures
  );
}
