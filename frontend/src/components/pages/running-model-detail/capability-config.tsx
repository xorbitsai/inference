import {
  AudioLines,
  Binary,
  FileText,
  FileSearch,
  ImagePlus,
  ImageUp,
  ListFilter,
  Mic,
  Music2,
  Paintbrush,
  ScanText,
  Video,
} from 'lucide-react';

import { ModelAbility } from '@/constants';
import { isEmpty } from '@/lib/is';

import {
  AudioToTextPanel,
  DocumentParsingPanel,
  FirstLastFrameVideoPanel,
  ImageToMeshPanel,
  ImageToWorldPanel,
  ImageToImagePanel,
  ImageToVideoPanel,
  InpaintingPanel,
  OcrPanel,
  EmbedPanel,
  RerankPanel,
  SpeakerEmbeddingPanel,
  SpeechPanel,
  TextPromptPanel,
  TextToImagePanel,
  TextToVideoPanel,
  TextToWorldPanel,
  VideoToWorldPanel,
} from './panels/form-panels';
import { ResultPanels } from './panels/result-panels';
import { decisionCapability } from './panels/decision-panel';
import {
  EMPTY_INDEX_TTS_EMOTION_VECTOR,
  isIndexTTSEmotionModel,
  parseIndexTTSEmotionVector,
} from './emotion-vector-utils';
import type { CapabilityConfig, TransformContext } from './types';
import {
  appendIfPresent,
  booleanValue,
  buildGenerationKwargs,
  fileToDataUrl,
  firstUpload,
  formatOCRPrompt,
  numberValue,
  parseJsonObject,
  sizeFromValues,
  stringValue,
  uploadList,
  usesFixedVideoSampling,
} from './utils';
import { parseScalarSeed } from './seed-utils';
import { getSpeechOptions } from './speech-options';
import { validateDocumentFile } from './document-upload-utils';

function appendKwargsIfPresent(formData: FormData, kwargs: Record<string, unknown>) {
  if (isEmpty(kwargs)) {
    return;
  }

  formData.append('kwargs', JSON.stringify(kwargs));
}

function withKwargsIfPresent<T extends Record<string, unknown>>(
  body: T,
  kwargs: Record<string, unknown>
) {
  if (isEmpty(kwargs)) {
    return body;
  }

  return {
    ...body,
    kwargs: JSON.stringify(kwargs),
  };
}

const imageDefaults = {
  prompt: '',
  negative_prompt: '',
  n: 1,
  width: 1024,
  height: 1024,
  guidance_scale: -1,
  num_inference_steps: -1,
  padding_image_to_multiple: -1,
  strength: 0.6,
  sampler_name: 'default',
  seed: '-1',
};

const videoDefaults = {
  prompt: '',
  negative_prompt: '',
  n: 1,
  width: 512,
  height: 512,
  num_frames: 16,
  fps: 8,
  num_inference_steps: 25,
  guidance_scale: 7.5,
  seed: -1,
};

const ltx25DistilledDefaults = {
  width: 960,
  height: 544,
  num_frames: 121,
  fps: 24,
  num_inference_steps: undefined,
  guidance_scale: undefined,
};

const ltx25DevDefaults = {
  ...ltx25DistilledDefaults,
  num_inference_steps: 30,
  guidance_scale: 3,
};

const phaiM1Dimensions = { width: 768, height: 512 };
const phaiM1DistilledDefaults = { ...ltx25DistilledDefaults, ...phaiM1Dimensions };
const phaiM1DevDefaults = { ...ltx25DevDefaults, ...phaiM1Dimensions };

function getVideoInitialValueOverrides({
  model_name,
}: Pick<TransformContext['model'], 'model_name'>) {
  if (model_name === 'Phai-M1-distilled') return phaiM1DistilledDefaults;
  if (model_name === 'Phai-M1-dev') return phaiM1DevDefaults;
  if (usesFixedVideoSampling(model_name)) return ltx25DistilledDefaults;
  if (model_name === 'LTX-2.5-Dev') return ltx25DevDefaults;
  return undefined;
}

const imageKwargsExample = {
  guidance_scale: 7.5,
  num_inference_steps: 25,
  seed: [11],
};

const videoKwargsExample = {
  width: 512,
  height: 512,
  num_frames: 16,
  fps: 8,
  num_inference_steps: 25,
  guidance_scale: 7.5,
  seed: 11,
};

function getVideoKwargsExampleField(modelName?: string) {
  const modelDefaults = modelName
    ? getVideoInitialValueOverrides({ model_name: modelName })
    : undefined;
  return {
    key: 'kwargs',
    value: modelDefaults
      ? buildGenerationKwargs({ ...modelDefaults, seed: videoKwargsExample.seed })
      : videoKwargsExample,
    stringify: true,
    comment: 'Optional(other key/value)',
  };
}

function commonImageBody(context: TransformContext, fallbackSize?: string) {
  const { modelUid, values } = context;
  const kwargs = buildMediaKwargs(context, {
    excludeKeys: ['width', 'height'],
    seedMode: 'image-list',
  });

  return withKwargsIfPresent(
    {
      model: modelUid,
      prompt: stringValue(values.prompt),
      negative_prompt: stringValue(values.negative_prompt) || undefined,
      n: Math.max(1, Math.round(numberValue(values.n, 1))),
      size: sizeFromValues(values, fallbackSize),
      response_format: 'b64_json',
    },
    kwargs
  );
}

function appendCommonMediaFormData(formData: FormData, context: TransformContext) {
  const { modelUid, values } = context;
  const size = sizeFromValues(values);
  const kwargs = buildMediaKwargs(context, {
    excludeKeys: ['width', 'height'],
    seedMode: 'image-list',
  });

  formData.append('model', modelUid);
  appendIfPresent(formData, 'prompt', values.prompt);
  appendIfPresent(formData, 'negative_prompt', values.negative_prompt);
  appendIfPresent(formData, 'n', Math.max(1, Math.round(numberValue(values.n, 1))));
  appendIfPresent(formData, 'size', size);
  formData.append('response_format', 'b64_json');
  appendKwargsIfPresent(formData, kwargs);
}

function buildMediaKwargs(
  { model, values, requestId }: TransformContext,
  options?: Parameters<typeof buildGenerationKwargs>[2]
) {
  const kwargs = buildGenerationKwargs(values, requestId, options);
  if (model.lightning_inference_steps !== undefined) {
    const useLightning = values.use_lightning !== false;
    kwargs.use_lightning = useLightning;
    if (useLightning && model.lightning_inference_steps !== null) delete kwargs.num_inference_steps;
  }
  return kwargs;
}

function buildVideoKwargs(context: TransformContext) {
  const kwargs = buildMediaKwargs(context);
  if (usesFixedVideoSampling(context.model.model_name)) {
    delete kwargs.num_inference_steps;
    delete kwargs.guidance_scale;
  }
  return kwargs;
}

function commonVideoBody(context: TransformContext) {
  const { modelUid, values } = context;

  return withKwargsIfPresent(
    {
      model: modelUid,
      prompt: stringValue(values.prompt),
      negative_prompt: stringValue(values.negative_prompt) || undefined,
    },
    buildVideoKwargs(context)
  );
}

function appendCommonVideoFormData(formData: FormData, context: TransformContext) {
  const { modelUid, values } = context;

  formData.append('model', modelUid);
  appendIfPresent(formData, 'prompt', values.prompt);
  appendIfPresent(formData, 'negative_prompt', values.negative_prompt);
  appendKwargsIfPresent(formData, buildVideoKwargs(context));
}

async function commonWorldBody(context: TransformContext, mediaKey?: 'image' | 'video') {
  const { modelUid, model, values, requestId, t } = context;
  const media = mediaKey ? firstUpload(values, mediaKey) : undefined;
  const extraBody = parseJsonObject(values.model_kwargs);
  const generationConfig = parseJsonObject(values.generation_config);

  if (model.model_family === 'Astra' || model.model_name === 'Astra') {
    const cameraMotion = Number(values.astra_camera_motion);
    if (Number.isInteger(cameraMotion) && cameraMotion >= 1 && cameraMotion <= 7) {
      const kwargsCameraMotion = extraBody.cam_type;
      const configCameraMotion = generationConfig.cam_type;
      if (kwargsCameraMotion !== undefined && configCameraMotion !== undefined) {
        throw new Error(
          t?.('runningModels.detail.astraCameraMotionDuplicate') ||
            'Set Astra cam_type in only one advanced JSON field.'
        );
      }
      const advancedCameraMotion = kwargsCameraMotion ?? configCameraMotion;
      if (advancedCameraMotion !== undefined && Number(advancedCameraMotion) !== cameraMotion) {
        throw new Error(
          t?.('runningModels.detail.astraCameraMotionConflict') ||
            'Astra cam_type conflicts with the selected Camera motion. Use the selector as the source of truth.'
        );
      }
      if (advancedCameraMotion === undefined) {
        extraBody.cam_type = cameraMotion;
      }
    }
  }

  if (requestId) {
    extraBody.request_id = requestId;
  }

  return {
    model: modelUid,
    prompt: stringValue(values.prompt),
    ...(media && mediaKey ? { [mediaKey]: await fileToDataUrl(media.file) } : {}),
    generation_config: generationConfig,
    extra_body: extraBody,
  };
}

const worldDefaults = {
  prompt: '',
  astra_camera_motion: 1,
  generation_config: '{\n  "response_format": "b64_json"\n}',
  model_kwargs: '{}',
};

const worldGenerationConfigExample = {
  response_format: 'b64_json',
};

function audioTextFormData(context: TransformContext) {
  const { modelUid, values } = context;
  const audio = firstUpload(values, 'file');
  const formData = new FormData();

  formData.append('model', modelUid);
  if (audio) formData.append('file', audio.file);
  appendIfPresent(formData, 'language', values.language);
  appendIfPresent(formData, 'prompt', values.prompt);
  appendIfPresent(formData, 'response_format', values.response_format || 'json');
  appendIfPresent(formData, 'temperature', numberValue(values.temperature, 0));

  return formData;
}

function audioEmbeddingFormData(context: TransformContext) {
  const { modelUid, values } = context;
  const audio = firstUpload(values, 'file');
  const formData = new FormData();

  formData.append('model', modelUid);
  if (audio) formData.append('file', audio.file);
  return formData;
}

export const CAPABILITY_CONFIGS: Partial<Record<ModelAbility, CapabilityConfig>> = {
  [ModelAbility.Decision]: decisionCapability,
  [ModelAbility.Generate]: {
    ability: ModelAbility.Generate,
    label: 'Generate',
    labelKey: 'launchModel.generate',
    icon: FileText,
    requestApi: '/v1/completions',
    stream: true,
    codeExample: {
      method: 'POST',
      contentType: 'json',
      fields: [
        { key: 'model', required: true },
        { key: 'prompt', required: true, value: 'Hello, what can you do?' },
        { key: 'max_tokens', value: 256, comment: 'Optional' },
        { key: 'temperature', value: 1, comment: 'Optional' },
      ],
    },
    initialValues: {
      prompt: '',
      max_tokens: 0,
      temperature: 1,
    },
    formPanel: TextPromptPanel,
    resultPanel: ResultPanels.Universal,
    transformValues: ({ modelUid, values }) => ({
      model: modelUid,
      prompt: stringValue(values.prompt),
      stream: true,
      temperature: numberValue(values.temperature, 1),
      ...(numberValue(values.max_tokens, 0) > 0
        ? { max_tokens: Math.round(numberValue(values.max_tokens, 0)) }
        : {}),
    }),
  },
  [ModelAbility.Embed]: {
    ability: ModelAbility.Embed,
    label: 'Embedding',
    labelKey: 'launchModel.embed',
    icon: Binary,
    requestApi: '/v1/embeddings',
    codeExample: {
      method: 'POST',
      contentType: 'json',
      fields: [
        { key: 'model', required: true },
        {
          key: 'input',
          required: true,
          value: 'Xinference helps serve models through OpenAI-compatible APIs.',
        },
      ],
    },
    initialValues: {
      model_ability: ModelAbility.Embed,
      input: '',
      image: [],
      video: '',
      audio: '',
    },
    formPanel: EmbedPanel,
    resultPanel: ResultPanels.Universal,
    transformValues: async ({ modelUid, values }) => {
      const ability = stringValue(values.model_ability, ModelAbility.Embed);
      let input: string | Record<string, string> = stringValue(values.input);

      if (ability === ModelAbility.EmbedVision) {
        const image = firstUpload(values, 'image');
        input = { image: image ? await fileToDataUrl(image.file) : '' };
      } else if (ability === ModelAbility.EmbedVideo) {
        input = { video: stringValue(values.video) };
      } else if (ability === ModelAbility.EmbedAudio) {
        input = { audio: stringValue(values.audio) };
      }

      return {
        model: modelUid,
        input,
      };
    },
  },
  [ModelAbility.SpeakerEmbedding]: {
    ability: ModelAbility.SpeakerEmbedding,
    label: 'Speaker Embedding',
    labelKey: 'launchModel.speaker_embedding',
    icon: Binary,
    requestApi: '/v1/audio/embeddings',
    codeExample: {
      method: 'POST',
      contentType: 'form',
      fields: [
        { key: 'model', required: true },
        { key: 'file', required: true, type: 'file', value: '/path/to/speaker.wav' },
      ],
    },
    initialValues: { file: [] },
    submitLabel: 'Extract embedding',
    submitLabelKey: 'runningModels.detail.extractEmbedding',
    formPanel: SpeakerEmbeddingPanel,
    resultPanel: ResultPanels.Universal,
    transformValues: audioEmbeddingFormData,
  },
  [ModelAbility.Rerank]: {
    ability: ModelAbility.Rerank,
    label: 'Rerank',
    labelKey: 'launchModel.rerank',
    icon: ListFilter,
    requestApi: '/v1/rerank',
    codeExample: {
      method: 'POST',
      contentType: 'json',
      fields: [
        { key: 'model', required: true },
        { key: 'query', required: true, value: 'What is Xinference?' },
        {
          key: 'documents',
          required: true,
          value: [
            'Xinference is a model-serving platform.',
            'The weather is sunny today.',
            'It provides OpenAI-compatible APIs for models.',
          ],
        },
      ],
    },
    initialValues: {
      model_ability: ModelAbility.Rerank,
      query: '',
      documents: ['', ''],
    },
    formPanel: RerankPanel,
    resultPanel: ResultPanels.Universal,
    transformValues: ({ modelUid, values }) => {
      const ability = stringValue(values.model_ability, ModelAbility.Rerank);
      const documents = Array.isArray(values.documents)
        ? values.documents.map((item) => stringValue(item).trim()).filter(Boolean)
        : [];

      return {
        model: modelUid,
        query: stringValue(values.query),
        documents: documents.map((document) => {
          if (ability === ModelAbility.RerankVideo) return { video: document };
          if (ability === ModelAbility.RerankVision) return { image: document };
          if (ability === ModelAbility.RerankAudio) return { audio: document };
          return document;
        }),
      };
    },
  },

  [ModelAbility.Ocr]: {
    ability: ModelAbility.Ocr,
    label: 'OCR',
    labelKey: 'launchModel.ocr',
    icon: ScanText,
    requestApi: '/v1/images/ocr',
    codeExample: {
      method: 'POST',
      contentType: 'form',
      fields: [
        { key: 'model', required: true },
        { key: 'image', required: true, type: 'file', value: '/path/to/file.png' },
        {
          key: 'kwargs',
          value: { prompt: 'OCR', model_size: 'gundam', eval_mode: true },
          stringify: true,
          comment: 'Optional(other key/value)',
        },
      ],
    },
    initialValues: {
      image: [],
      ocr_type: 'ocr',
      model_size: 'gundam',
      test_compress: false,
      save_results: false,
    },
    formPanel: OcrPanel,
    resultPanel: ResultPanels.Universal,
    transformValues: ({ modelUid, values }) => {
      const image = firstUpload(values, 'image');
      const ocrType = stringValue(values.ocr_type, 'ocr');
      const formData = new FormData();

      formData.append('model', modelUid);
      if (image) formData.append('image', image.file);
      formData.append(
        'kwargs',
        JSON.stringify({
          prompt: formatOCRPrompt(ocrType),
          model_size: stringValue(values.model_size, 'gundam'),
          test_compress: booleanValue(values.test_compress),
          save_results: booleanValue(values.save_results),
          eval_mode: true,
        })
      );

      return formData;
    },
  },
  [ModelAbility.Docanalyze]: {
    ability: ModelAbility.Docanalyze,
    label: 'Document Parsing',
    labelKey: 'launchModel.docanalyze',
    descriptionKey: 'launchModel.docanalyzeDescription',
    icon: FileSearch,
    requestApi: '/v1/images/docanalyze',
    codeExample: {
      method: 'POST',
      contentType: 'form',
      fields: [
        { key: 'model', required: true },
        { key: 'file', required: true, type: 'file', value: '/path/to/document.pdf' },
        {
          key: 'kwargs',
          value: { request_id: 'document-request-1' },
          stringify: true,
          comment: 'Optional(other key/value)',
        },
      ],
    },
    initialValues: {
      file: [],
    },
    submitLabel: 'Parse document',
    submitLabelKey: 'documentParsing.submit',
    formPanel: DocumentParsingPanel,
    resultPanel: ResultPanels.Universal,
    transformValues: ({ modelUid, values, requestId, t }) => {
      const file = firstUpload(values, 'file');
      if (!file)
        throw new Error(
          t?.('documentParsing.uploadRequired') || 'Upload a PDF or image before parsing.'
        );
      validateDocumentFile(file.file, t);
      const formData = new FormData();

      formData.append('model', modelUid);
      formData.append('file', file.file);
      appendKwargsIfPresent(formData, requestId ? { request_id: requestId } : {});

      return formData;
    },
  },
  [ModelAbility.Text2image]: {
    ability: ModelAbility.Text2image,
    label: 'Text to Image',
    labelKey: 'launchModel.text2image',
    icon: ImagePlus,
    requestApi: '/v1/images/generations',
    codeExample: {
      method: 'POST',
      contentType: 'json',
      fields: [
        { key: 'model', required: true },
        {
          key: 'prompt',
          required: true,
          value: 'A cute little cat wearing a tiny astronaut helmet',
        },
        { key: 'negative_prompt', value: 'low quality, blurry', comment: 'Optional' },
        { key: 'n', value: 1, required: true },
        { key: 'size', value: '1024*1024', required: true },
        { key: 'response_format', value: 'b64_json', required: true },
        {
          key: 'kwargs',
          value: imageKwargsExample,
          stringify: true,
          comment: 'Optional(other key/value)',
        },
      ],
    },
    initialValues: imageDefaults,
    showProgress: true,
    formPanel: TextToImagePanel,
    resultPanel: ResultPanels.Universal,
    transformValues: (context) => commonImageBody(context, '1024*1024'),
  },
  [ModelAbility.Image2image]: {
    ability: ModelAbility.Image2image,
    label: 'Image to Image',
    labelKey: 'launchModel.image2image',
    icon: ImageUp,
    requestApi: '/v1/images/variations',
    codeExample: {
      method: 'POST',
      contentType: 'form',
      fields: [
        { key: 'model', required: true },
        { key: 'image', required: true, type: 'file', value: '/path/to/file.png' },
        {
          key: 'prompt',
          required: true,
          value: 'Turn this image into a watercolor illustration',
        },
        { key: 'negative_prompt', value: 'low quality, blurry', comment: 'Optional' },
        { key: 'n', value: 1, required: true },
        { key: 'size', value: '1024*1024', required: true },
        { key: 'response_format', value: 'b64_json', required: true },
        {
          key: 'kwargs',
          value: {
            ...imageKwargsExample,
            strength: 0.6,
          },
          stringify: true,
          comment: 'Optional(other key/value)',
        },
      ],
    },
    initialValues: { ...imageDefaults, width: -1, height: -1, image: [] },
    showProgress: true,
    formPanel: ImageToImagePanel,
    resultPanel: ResultPanels.Universal,
    transformValues: (context) => {
      const formData = new FormData();
      appendCommonMediaFormData(formData, context);
      uploadList(context.values, 'image').forEach((item) => formData.append('image', item.file));
      return formData;
    },
  },
  [ModelAbility.Inpainting]: {
    ability: ModelAbility.Inpainting,
    label: 'Inpainting',
    labelKey: 'launchModel.inpainting',
    icon: Paintbrush,
    requestApi: '/v1/images/inpainting',
    codeExample: {
      method: 'POST',
      contentType: 'form',
      fields: [
        { key: 'model', required: true },
        { key: 'image', required: true, type: 'file', value: '/path/to/file.png' },
        { key: 'mask_image', required: true, type: 'file', value: '/path/to/mask.png' },
        { key: 'prompt', required: true, value: 'Replace the masked area with a blooming garden' },
        { key: 'negative_prompt', value: 'low quality, blurry', comment: 'Optional' },
        { key: 'n', value: 1, required: true },
        { key: 'size', value: '1024*1024', required: true },
        { key: 'response_format', value: 'b64_json', required: true },
        {
          key: 'kwargs',
          value: {
            ...imageKwargsExample,
            strength: 0.6,
          },
          stringify: true,
          comment: 'Optional(other key/value)',
        },
      ],
    },
    initialValues: { ...imageDefaults, width: -1, height: -1, image: [], mask_image: [] },
    showProgress: true,
    formPanel: InpaintingPanel,
    resultPanel: ResultPanels.Universal,
    transformValues: (context) => {
      const image = firstUpload(context.values, 'image');
      const mask = firstUpload(context.values, 'mask_image');
      const formData = new FormData();
      appendCommonMediaFormData(formData, context);
      if (image) formData.append('image', image.file);
      if (mask) formData.append('mask_image', mask.file);
      return formData;
    },
  },
  [ModelAbility.Text2video]: {
    ability: ModelAbility.Text2video,
    label: 'Text to Video',
    labelKey: 'launchModel.text2video',
    icon: Video,
    requestApi: '/v1/video/generations',
    codeExample: (modelName) => ({
      method: 'POST',
      contentType: 'json',
      fields: [
        { key: 'model', required: true },
        {
          key: 'prompt',
          required: true,
          value: 'A cute little cat walking through a sunny garden',
        },
        { key: 'negative_prompt', value: 'low quality, blurry', comment: 'Optional' },
        getVideoKwargsExampleField(modelName),
      ],
    }),
    initialValues: videoDefaults,
    getInitialValueOverrides: getVideoInitialValueOverrides,
    showProgress: true,
    formPanel: TextToVideoPanel,
    resultPanel: ResultPanels.Universal,
    transformValues: commonVideoBody,
  },
  [ModelAbility.Image2video]: {
    ability: ModelAbility.Image2video,
    label: 'Image to Video',
    labelKey: 'launchModel.image2video',
    icon: Video,
    requestApi: '/v1/video/generations/image',
    codeExample: (modelName) => ({
      method: 'POST',
      contentType: 'form',
      fields: [
        { key: 'model', required: true },
        { key: 'image', required: true, type: 'file', value: '/path/to/file.png' },
        { key: 'prompt', required: true, value: 'Animate the scene with gentle camera movement' },
        { key: 'negative_prompt', value: 'low quality, blurry', comment: 'Optional' },
        getVideoKwargsExampleField(modelName),
      ],
    }),
    initialValues: { ...videoDefaults, image: [] },
    getInitialValueOverrides: getVideoInitialValueOverrides,
    showProgress: true,
    formPanel: ImageToVideoPanel,
    resultPanel: ResultPanels.Universal,
    transformValues: (context) => {
      const image = firstUpload(context.values, 'image');
      const formData = new FormData();
      appendCommonVideoFormData(formData, context);
      if (image) formData.append('image', image.file);
      return formData;
    },
  },
  [ModelAbility.Firstlastframe2video]: {
    ability: ModelAbility.Firstlastframe2video,
    label: 'First/Last Frame Video',
    labelKey: 'launchModel.firstlastframe2video',
    icon: Video,
    requestApi: '/v1/video/generations/flf',
    codeExample: (modelName) => ({
      method: 'POST',
      contentType: 'form',
      fields: [
        { key: 'model', required: true },
        { key: 'first_frame', required: true, type: 'file', value: '/path/to/first-frame.png' },
        { key: 'last_frame', required: true, type: 'file', value: '/path/to/last-frame.png' },
        { key: 'prompt', required: true, value: 'Create a smooth transition between these frames' },
        { key: 'negative_prompt', value: 'low quality, blurry', comment: 'Optional' },
        getVideoKwargsExampleField(modelName),
      ],
    }),
    initialValues: { ...videoDefaults, first_frame: [], last_frame: [] },
    getInitialValueOverrides: getVideoInitialValueOverrides,
    showProgress: true,
    formPanel: FirstLastFrameVideoPanel,
    resultPanel: ResultPanels.Universal,
    transformValues: (context) => {
      const firstFrame = firstUpload(context.values, 'first_frame');
      const lastFrame = firstUpload(context.values, 'last_frame');
      const formData = new FormData();
      appendCommonVideoFormData(formData, context);
      if (firstFrame) formData.append('first_frame', firstFrame.file);
      if (lastFrame) formData.append('last_frame', lastFrame.file);
      return formData;
    },
  },
  [ModelAbility.ImageToMesh]: {
    ability: ModelAbility.ImageToMesh,
    label: 'Image to 3D Mesh',
    labelKey: 'launchModel.image_to_mesh',
    icon: ImageUp,
    requestApi: '/v1/meshes/generations',
    initialValues: { image: [], textured: 'false' },
    showProgress: true,
    responseType: 'blob',
    formPanel: ImageToMeshPanel,
    resultPanel: ResultPanels.Universal,
    transformValues: ({ model, modelUid, values, requestId }) => {
      const image = firstUpload(values, 'image');
      const formData = new FormData();
      formData.append('model', modelUid);
      if (image) formData.append('image', image.file);
      if (model.supports_mesh_texture === true && values.textured === 'true') {
        formData.append('textured', 'true');
      }
      appendIfPresent(formData, 'request_id', requestId);
      appendIfPresent(formData, 'seed', parseScalarSeed(values.seed));
      appendIfPresent(formData, 'num_inference_steps', values.num_inference_steps);
      return formData;
    },
  },
  [ModelAbility.Text2world]: {
    ability: ModelAbility.Text2world,
    label: 'Text to World',
    labelKey: 'launchModel.text2world',
    icon: Video,
    requestApi: '/v1/worlds/generations',
    codeExample: {
      method: 'POST',
      contentType: 'json',
      fields: [
        { key: 'model', required: true },
        {
          key: 'prompt',
          required: true,
          value: 'Move forward through the scene',
        },
        { key: 'generation_config', value: worldGenerationConfigExample },
        { key: 'extra_body', value: {}, comment: 'Optional model-specific controls' },
      ],
    },
    initialValues: worldDefaults,
    showProgress: true,
    formPanel: TextToWorldPanel,
    resultPanel: ResultPanels.Universal,
    transformValues: commonWorldBody,
  },
  [ModelAbility.Image2world]: {
    ability: ModelAbility.Image2world,
    label: 'Image to World',
    labelKey: 'launchModel.image2world',
    icon: Video,
    requestApi: '/v1/worlds/generations',
    codeExample: {
      method: 'POST',
      contentType: 'json',
      fields: [
        { key: 'model', required: true },
        {
          key: 'prompt',
          required: true,
          value: 'Move forward through the scene',
        },
        {
          key: 'image',
          required: true,
          value: 'data:image/png;base64,<BASE64_IMAGE>',
        },
        { key: 'generation_config', value: worldGenerationConfigExample },
        { key: 'extra_body', value: {}, comment: 'Optional model-specific controls' },
      ],
    },
    initialValues: { ...worldDefaults, image: [] },
    showProgress: true,
    formPanel: ImageToWorldPanel,
    resultPanel: ResultPanels.Universal,
    transformValues: (context) => commonWorldBody(context, 'image'),
  },
  [ModelAbility.Video2world]: {
    ability: ModelAbility.Video2world,
    label: 'Video to World',
    labelKey: 'launchModel.video2world',
    icon: Video,
    requestApi: '/v1/worlds/generations',
    codeExample: {
      method: 'POST',
      contentType: 'json',
      fields: [
        { key: 'model', required: true },
        {
          key: 'prompt',
          required: true,
          value: 'Continue exploring the scene',
        },
        {
          key: 'video',
          required: true,
          value: 'data:video/mp4;base64,<BASE64_VIDEO>',
        },
        { key: 'generation_config', value: worldGenerationConfigExample },
        { key: 'extra_body', value: {}, comment: 'Optional model-specific controls' },
      ],
    },
    initialValues: { ...worldDefaults, video: [] },
    showProgress: true,
    formPanel: VideoToWorldPanel,
    resultPanel: ResultPanels.Universal,
    transformValues: (context) => commonWorldBody(context, 'video'),
  },
  [ModelAbility.Audio2text]: {
    ability: ModelAbility.Audio2text,
    label: 'Audio to Text',
    labelKey: 'launchModel.audio2text',
    icon: Mic,
    requestApi: '/v1/audio/transcriptions',
    codeExample: {
      method: 'POST',
      contentType: 'form',
      fields: [
        { key: 'model', required: true },
        { key: 'file', required: true, type: 'file', value: '/path/to/audio.map3' },
        { key: 'prompt', value: 'Meeting notes about the product roadmap', comment: 'Optional' },
        { key: 'language', value: 'en', comment: 'Optional' },
        { key: 'temperature', value: 0, comment: 'Optional' },
      ],
    },
    initialValues: {
      file: [],
      language: '',
      prompt: '',
      response_format: 'json',
      temperature: 0,
    },
    formPanel: AudioToTextPanel,
    resultPanel: ResultPanels.Universal,
    transformValues: audioTextFormData,
  },
  [ModelAbility.Text2audio]: {
    ability: ModelAbility.Text2audio,
    label: 'Text to Audio',
    labelKey: 'launchModel.text2audio',
    icon: AudioLines,
    requestApi: '/v1/audio/speech',
    codeExample: {
      method: 'POST',
      contentType: 'json',
      fields: [
        { key: 'model', required: true },
        {
          key: 'input',
          required: true,
          value: 'Today is a wonderful day to build something useful.',
        },
        { key: 'voice', value: 'Voice ID', comment: 'Optional' },
        { key: 'speed', value: 1, comment: 'Optional' },
        { key: 'response_format', value: 'mp3', comment: 'Optional' },
        { key: 'stream', value: false, comment: 'Optional' },
        {
          key: 'kwargs',
          value: { seed: 11 },
          stringify: true,
          comment: 'Optional(other key/value)',
        },
      ],
    },
    initialValues: {
      input: '',
      voice: '',
      speed: 1,
      response_format: 'mp3',
      stream: false,
      seed: -1,
      prompt_speech: [],
      prompt_text: '',
      language: '',
      instruct: '',
      use_emo_vector: false,
      emo_vector: [...EMPTY_INDEX_TTS_EMOTION_VECTOR],
    },
    formPanel: SpeechPanel,
    resultPanel: ResultPanels.Universal,
    responseType: 'audio-stream',
    transformValues: ({ modelUid, model, values }) => {
      const supportsVoiceCloning = model.model_ability.includes(
        ModelAbility.Text2audioVoiceCloning
      );
      const supportsVoiceDesign = model.model_ability.includes(ModelAbility.Text2audioVoiceDesign);
      const promptSpeech = supportsVoiceCloning ? firstUpload(values, 'prompt_speech') : undefined;
      const kwargs: Record<string, unknown> = {};
      const language = stringValue(values.language).trim();
      const instruct = stringValue(values.instruct).trim();
      const seed = parseScalarSeed(values.seed);
      const { acceptsLanguage, acceptsPromptText, canStream, isZonos3, responseFormat } =
        getSpeechOptions(model, values.response_format);
      const promptText = acceptsPromptText ? stringValue(values.prompt_text).trim() : '';
      const speed = isZonos3 ? 1 : numberValue(values.speed, 1);
      const stream = canStream && booleanValue(values.stream);

      if (seed !== undefined) {
        kwargs.seed = seed;
      }

      if (acceptsLanguage && language) {
        kwargs.language = language;
      }

      if (promptSpeech) {
        if (promptText) {
          kwargs.prompt_text = promptText;
        }
      } else if (supportsVoiceDesign) {
        if (instruct) {
          kwargs.instruct = instruct;
        }
      } else if (promptText) {
        kwargs.prompt_text = promptText;
      }

      if (
        isIndexTTSEmotionModel(model.model_family, model.model_name) &&
        booleanValue(values.use_emo_vector)
      ) {
        const emotionVector = parseIndexTTSEmotionVector(values.emo_vector);
        if (emotionVector) {
          kwargs.emo_vector = emotionVector;
        }
      }

      if (promptSpeech) {
        const formData = new FormData();
        formData.append('model', modelUid);
        formData.append('input', stringValue(values.input));
        formData.append('voice', stringValue(values.voice));
        formData.append('speed', String(speed));
        formData.append('response_format', responseFormat);
        formData.append('stream', String(stream));
        formData.append('prompt_speech', promptSpeech.file);
        appendKwargsIfPresent(formData, kwargs);
        return formData;
      }
      return withKwargsIfPresent(
        {
          model: modelUid,
          input: stringValue(values.input),
          voice: values.voice || undefined,
          speed,
          response_format: responseFormat,
          stream,
        },
        kwargs
      );
    },
  },
  [ModelAbility.Text2music]: {
    ability: ModelAbility.Text2music,
    label: 'Music Generation',
    labelKey: 'launchModel.text2music',
    icon: Music2,
    requestApi: '/v1/audio/speech',
    codeExample: {
      method: 'POST',
      contentType: 'json',
      fields: [
        { key: 'model', required: true },
        {
          key: 'input',
          required: true,
          value: '[Verse]\nMorning light across the city\n[Chorus]\nSing it back to me',
        },
        {
          key: 'kwargs',
          required: true,
          value: JSON.stringify({
            instruct: 'Warm acoustic pop with intimate vocals',
            seed: 7,
            duration: 60,
          }),
        },
        { key: 'voice', required: true, value: 'default' },
        { key: 'response_format', required: true, value: 'wav' },
      ],
    },
    initialValues: {
      input: '',
      instruct: '',
      seed: -1,
      duration: 60,
      response_format: 'wav',
      stream: false,
    },
    formPanel: SpeechPanel,
    resultPanel: ResultPanels.Universal,
    responseType: 'audio-stream',
    transformValues: ({ modelUid, model, values }) => {
      const { isAceMusic, canStream, responseFormat } = getSpeechOptions(
        model,
        values.response_format
      );
      const autoDuration = isAceMusic && (values.duration == null || values.duration === '');
      return {
        model: modelUid,
        input: stringValue(values.input),
        voice: 'default',
        response_format: responseFormat,
        stream: canStream && booleanValue(values.stream),
        kwargs: JSON.stringify({
          ...(isAceMusic ? parseJsonObject(values.model_kwargs) : {}),
          instruct: stringValue(values.instruct),
          seed: parseScalarSeed(values.seed) ?? -1,
          duration: autoDuration ? undefined : numberValue(values.duration, 60),
        }),
      };
    },
  },
};
