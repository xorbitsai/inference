export const XINFERENCE_DOCS_URL = 'https://inference.readthedocs.io';
export const XINFERENCE_BASE_URL = 'https://xinference.co';
const XINFERENCE_CLOUD_ORIGIN = 'https://cloud.xinference.co';
export const XINFERENCE_MODEL_API_BASE_URL = `${XINFERENCE_CLOUD_ORIGIN}/v1`;
// Use Cloud's English fallback until matching localized routes are available.
export const XINFERENCE_MODEL_API_URL = `${XINFERENCE_CLOUD_ORIGIN}/en/hosted-models`;
export const XINFERENCE_CLOUD_KEYS_URL = `${XINFERENCE_CLOUD_ORIGIN}/en/api-keys`;
export const XINFERENCE_CN_URL = 'https://xinference.cn';
export const XINFERENCE_GITHUB = 'https://github.com/xorbitsai';
export const XAGENT_BASE_URL = 'https://xagent.co';

export const LOGIN_PATH = '/login';
export const SETUP_PATH = '/setup';
export const HIDE_SIDEBAR_PATHS = [LOGIN_PATH, SETUP_PATH];
export const NO_AUTH = 'no_auth';
// sessionStorage flag: set by the setup page right before it navigates to
// /login, so the login page can show a one-time "account created" toast
// without threading router state through a full page navigation.
export const SETUP_COMPLETE_FLAG = 'xinference_setup_complete';

export const LANGUAGES = [
  { label: 'English', value: 'en' },
  { label: '简体中文（中国大陆）', value: 'zh' },
  { label: '繁體中文（中國台灣）', value: 'zh-TW' },
  { label: '한국어', value: 'ko' },
  { label: '日本語', value: 'ja' },
] as const;
export const LANGUAGES_KEYS = LANGUAGES.map((lang) => lang.value);
export const DEFAULT_LANGUAGE = 'en';

export enum RequestEvents {
  // 401
  UNAUTHORIZED = 'UNAUTHORIZED',
  // 403
  FORBIDDEN = 'FORBIDDEN',
  AUTH_BANNED = 'AUTH_BANNED',
  SERVER_ERROR = 'SERVER_ERROR',
  SHOW_LOGIN_MODAL = 'SHOW_LOGIN_MODAL',
}

export enum ModelType {
  LLM = 'LLM',
  Embedding = 'embedding',
  Rerank = 'rerank',
  Decision = 'decision',
  Image = 'image',
  Audio = 'audio',
  Video = 'video',
  World = 'world',
  ThreeD = '3d',
  Custom = 'custom',
  Flexible = 'flexible',
}

export enum ModelAbility {
  Generate = 'generate',
  Chat = 'chat',
  Decision = 'decision',
  Vision = 'vision',
  Tools = 'tools',
  Reasoning = 'reasoning',
  Audio = 'audio',
  Video = 'video',
  Omni = 'omni',
  FullDuplex = 'full_duplex',
  Hybrid = 'hybrid',
  Embed = 'embed',
  Rerank = 'rerank',
  EmbedVision = 'embed_vision',
  EmbedVideo = 'embed_video',
  EmbedAudio = 'embed_audio',
  RerankVision = 'rerank_vision',
  RerankVideo = 'rerank_video',
  RerankAudio = 'rerank_audio',
  Text2image = 'text2image',
  Image2image = 'image2image',
  Inpainting = 'inpainting',
  Audio2text = 'audio2text',
  Audio2textStreamingOnly = 'audio2text_streaming_only',
  SpeakerEmbedding = 'speaker_embedding',
  Text2audio = 'text2audio',
  Text2music = 'text2music',
  Audio2audio = 'audio2audio',
  Text2video = 'text2video',
  Image2video = 'image2video',
  Text2world = 'text2world',
  Image2world = 'image2world',
  Video2world = 'video2world',
  ImageToMesh = 'image_to_mesh',
  Ocr = 'ocr',
  Firstlastframe2video = 'firstlastframe2video',
  Text2audioVoiceCloning = 'text2audio_voice_cloning',
  Text2audioVoiceDesign = 'text2audio_voice_design',
  Text2audioZeroShot = 'text2audio_zero_shot',
  Text2audioEmotionControl = 'text2audio_emotion_control',
  Docanalyze = 'docanalyze',
}

export const CUSTOM_MODEL_OPTIONS = [
  { value: ModelType.LLM, labelKey: 'model.languageModels' },
  { value: ModelType.Embedding, labelKey: 'model.embeddingModels' },
  { value: ModelType.Rerank, labelKey: 'model.rerankModels' },
  { value: ModelType.Image, labelKey: 'model.imageModels' },
  { value: ModelType.Audio, labelKey: 'model.audioModels' },
  { value: ModelType.Flexible, labelKey: 'model.flexibleModels' },
];
export const ASSISTANT_SETTINGS_CHANGED_EVENT = 'xinference-assistant-settings-change';
