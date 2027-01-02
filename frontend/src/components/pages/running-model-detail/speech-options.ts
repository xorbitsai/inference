import { ModelAbility } from '@/constants';
import type { RunningModelDetail } from '@/types/services';

import { canPlayPcmStream } from './audio-stream';
import { stringValue } from './utils';

export function getSpeechOptions(
  model: Pick<RunningModelDetail, 'model_family' | 'model_name' | 'model_engine' | 'model_ability'>,
  format: unknown
) {
  if (model.model_ability.includes(ModelAbility.Text2music)) {
    const isAceMusic = model.model_name === 'ACE-Music-V1-Flash';
    const responseFormat = stringValue(format).trim().toLowerCase() || 'wav';
    return {
      isAceMusic,
      responseFormat,
      canStream: isAceMusic,
      pcmSampleRate: isAceMusic && responseFormat === 'pcm' ? 48000 : undefined,
      pcmChannels: 2,
    };
  }

  const isZonos3Mini = model.model_family === 'zonos3_mini' || model.model_name === 'ZONOS3-Mini';
  const isZonos3Small =
    model.model_family === 'zonos3_small' || model.model_name === 'ZONOS3-Small';
  const isZonos3 = isZonos3Mini || isZonos3Small;
  const engine = model.model_engine?.toLowerCase();
  const selectedFormat = stringValue(format).trim().toLowerCase() || 'mp3';
  const offerPcm =
    ((isZonos3Mini && (engine === 'sglang-omni' || engine === 'mlx' || engine === 'ggml')) ||
      (isZonos3Small && (engine === 'sglang-omni' || engine === 'pytorch' || engine === 'ggml'))) &&
    canPlayPcmStream();
  const responseFormat = isZonos3 && selectedFormat === 'pcm' && !offerPcm ? 'mp3' : selectedFormat;

  return {
    isZonos3,
    isZonos3Mini,
    isZonos3Small,
    responseFormat,
    offerPcm,
    canStream: !isZonos3 || (offerPcm && responseFormat === 'pcm'),
    acceptsLanguage: !isZonos3 || engine !== 'sglang-omni',
    acceptsPromptText: !isZonos3Mini,
    pcmSampleRate: isZonos3 && responseFormat === 'pcm' ? 44100 : undefined,
  };
}
