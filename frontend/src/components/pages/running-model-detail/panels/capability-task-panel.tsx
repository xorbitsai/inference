'use client';

import { useModelGeneration } from './use-model-generation';
import type { GenerationInput } from '@/lib/generation-tasks';
import { StopGeneration, TaskOutput } from '@/components/layout/generation-drawer';
import { modelInstanceUrl } from '@/lib/model-instance-url';
import {
  type ReactNode,
  useMemo,
  useRef,
  useState,
  useImperativeHandle,
  forwardRef,
  useEffect,
  useCallback,
} from 'react';
import { Copy, RotateCcw, Sparkles } from 'lucide-react';

import { Button } from '@/components/ui/button';
import { Form } from '@/components/ui/form';
import { ModelAbility, ModelType, RequestEvents } from '@/constants';
import { createForm } from '@/hooks/use-form';
import { useI18n } from '@/contexts/i18n-context';
import request from '@/lib/request';
import { EventStreamController, postEventStreamFetcher } from '@/lib/eventStream';
import { eventBus } from '@/lib/event-bus';
import { cn, copyToClipboard, sleep } from '@/lib/utils';
import { isNumber } from '@/lib/is';
import { normalizeProgressTiming, type GenerationProgressTiming } from '@/lib/generation-progress';
import type {
  RunningModelDetail,
  CompletionResponse,
  RerankResponse,
  EmbeddingsResponse,
  AudioEmbeddingResponse,
} from '@/types/services';
import type { FormValues } from '@/types/form';

import { AudioStreamSession, isAudioStreamResult, pcmAudioToWav } from '../audio-stream';
import { getSpeechOptions } from '../speech-options';
import type { CapabilityConfig } from '../types';
import { booleanValue, createId, stringValue } from '../utils';
import { MeshResultPanel } from './mesh-result-panel';

interface CapabilityTaskPanelProps {
  config: CapabilityConfig;
  model: RunningModelDetail;
  modelUid: string;
  reuse?: GenerationInput;
}

export interface CapabilityTaskPanelMethod {
  reset: () => void;
}
type ProgressResponse = { progress?: number } & Partial<GenerationProgressTiming>;

function normalizeProgress(response: ProgressResponse) {
  if (!isNumber(response?.progress)) {
    return undefined;
  }
  return Math.max(0, Math.min(100, response.progress * 100));
}

function formatLatency(latencyMs: number) {
  return latencyMs < 1000 ? String(latencyMs) + ' ms' : (latencyMs / 1000).toFixed(2) + ' s';
}

function audioFileName(modelName: string, blob: Blob) {
  const mimeSubtype = blob.type.split(';', 1)[0].split('/')[1];
  const extension = mimeSubtype === 'mpeg' ? 'mp3' : mimeSubtype || 'mp3';
  const timestamp = new Date().toLocaleString('sv-SE').replace(/\D/g, '');
  const safeModelName = modelName.replace(/[<>:"/\\|?*]/g, '_');
  return `${safeModelName}_${timestamp}.${extension}`;
}

const CapabilityTaskPanel = forwardRef<CapabilityTaskPanelMethod, CapabilityTaskPanelProps>(
  ({ config, model, modelUid, reuse }, ref) => {
    const { t } = useI18n();
    const overrides = config.getInitialValueOverrides?.(model);
    // Changing initialValues alone does not replace mounted field values.
    const { form, modelDefaults } = useMemo(
      () => ({ form: createForm(), modelDefaults: overrides }),
      [overrides]
    );
    const initialValues = modelDefaults
      ? { ...config.initialValues, ...modelDefaults }
      : config.initialValues;
    const generation = useModelGeneration(
      form,
      modelUid,
      model.model_name || modelUid,
      config.ability === ModelAbility.Text2image
        ? 'text_to_image'
        : config.ability === ModelAbility.Text2video
          ? 'text_to_video'
          : undefined,
      reuse
    );
    const job = generation.task;
    const runTokenRef = useRef(0);
    const activeRequestRef = useRef<
      { modelUid: string; requestId: string; runToken: number } | undefined
    >(undefined);
    const audioStreamRef = useRef<AudioStreamSession | undefined>(undefined);
    const completionStreamRef = useRef<EventStreamController | undefined>(undefined);
    const ResultPanel = config.resultPanel;
    const FormPanel = config.formPanel;
    const Icon = config.icon;
    const [result, setResult] = useState<unknown>();
    const [resultValues, setResultValues] = useState<FormValues | undefined>();
    const [loading, setLoading] = useState(false);
    const [completionStreaming, setCompletionStreaming] = useState(false);
    const [progress, setProgress] = useState<number | undefined>();
    const [progressTiming, setProgressTiming] = useState<GenerationProgressTiming>();
    const [latencyMs, setLatencyMs] = useState<number | undefined>();
    const showLiveProgress = Boolean(
      config.showProgress &&
      (model.model_type !== ModelType.World ||
        model.model_family === 'Astra' ||
        model.model_name === 'Astra' ||
        model.model_family === 'HY-WorldPlay' ||
        model.model_name === 'HY-WorldPlay-5B')
    );

    const showCopyResult = useMemo(() => {
      return (
        config.ability === ModelAbility.Generate ||
        config.ability === ModelAbility.SpeakerEmbedding ||
        model.model_type === ModelType.Rerank ||
        model.model_type === ModelType.Embedding
      );
    }, [config.ability, model.model_type]);
    const copyResultValue = useMemo(() => {
      if (result === undefined) {
        return '';
      }
      if (config.ability === ModelAbility.Generate) {
        const text = (result as CompletionResponse)?.choices?.[0]?.text;
        return typeof text === 'string' ? text : '';
      }
      if (config.ability === ModelAbility.SpeakerEmbedding) {
        const embedding = (result as AudioEmbeddingResponse)?.embedding;
        try {
          return JSON.stringify(embedding, null, 2) || '';
        } catch {
          return String(embedding);
        }
      }
      if (model.model_type === ModelType.Rerank) {
        const results = (result as RerankResponse)?.results;
        try {
          return JSON.stringify(results, null, 2) || '';
        } catch {
          return String(results);
        }
      }

      if (model.model_type === ModelType.Embedding) {
        const data = (result as EmbeddingsResponse)?.data;
        try {
          return JSON.stringify(data, null, 2) || '';
        } catch {
          return String(data);
        }
      }

      return '';
    }, [result, config.ability, model.model_type]);

    const trackProgress = async (
      requestId: string,
      runToken: number,
      isFinished: () => boolean
    ) => {
      await sleep(1000);

      while (runTokenRef.current === runToken && !isFinished()) {
        try {
          const response = await request.get<ProgressResponse>(
            `/v1/requests/${requestId}/progress`
          );
          const nextProgress = normalizeProgress(response);

          if (nextProgress !== undefined && runTokenRef.current === runToken && !isFinished()) {
            setProgress(nextProgress);
            setProgressTiming(normalizeProgressTiming(response));
          }
        } catch {
          if (runTokenRef.current === runToken && !isFinished()) {
            setProgressTiming((previous) => previous && { ...previous, eta_seconds: null });
          }
        }

        await sleep(1000);
      }
    };

    const abortActiveRequest = useCallback(() => {
      const activeRequest = activeRequestRef.current;
      activeRequestRef.current = undefined;
      if (!activeRequest) return;

      void request
        .post(
          modelInstanceUrl(
            activeRequest.modelUid,
            `/requests/${encodeURIComponent(activeRequest.requestId)}/abort`
          ),
          { block_duration: 30 }
        )
        .catch(() => undefined);
    }, []);

    const disposeCompletionStream = useCallback(() => {
      completionStreamRef.current?.terminate();
      completionStreamRef.current = undefined;
      setCompletionStreaming(false);
    }, []);

    const disposeAudioStream = useCallback(() => {
      audioStreamRef.current?.dispose();
      audioStreamRef.current = undefined;
    }, []);

    const submit = () => {
      if (generation.enabled) {
        void generation.submit(() =>
          config.transformValues({ modelUid, model, values: form.getFieldsValue(), t })
        );
        return;
      }
      disposeAudioStream();
      disposeCompletionStream();
      const runToken = runTokenRef.current + 1;
      const requestId = config.showProgress ? createId('request') : undefined;
      let finished = false;

      runTokenRef.current = runToken;
      if (requestId) {
        activeRequestRef.current = { modelUid, requestId, runToken };
      }
      const startedAt = performance.now();
      setLoading(true);
      setLatencyMs(undefined);
      setProgress(showLiveProgress ? 0 : undefined);
      setProgressTiming(showLiveProgress ? { elapsed_seconds: 0, eta_seconds: null } : undefined);

      const values = form.getFieldsValue();
      const speechOptions =
        config.responseType === 'audio-stream'
          ? getSpeechOptions(model, values.response_format)
          : undefined;
      const audioStreamSession =
        speechOptions?.canStream && booleanValue(values.stream)
          ? new AudioStreamSession(
              speechOptions.responseFormat,
              speechOptions.pcmSampleRate,
              speechOptions.pcmChannels
            )
          : undefined;

      if (audioStreamSession) {
        audioStreamRef.current = audioStreamSession;
        setResult(audioStreamSession.result());
        setResultValues(values);
      } else {
        setResult(undefined);
        setResultValues(undefined);
      }

      let requestStarted = false;
      let streamResponseStarted = false;
      const requestPromise = Promise.resolve(
        config.transformValues({ modelUid, model, values, requestId, t })
      ).then(async (body) => {
        if (runTokenRef.current !== runToken) return;

        requestStarted = true;
        if (config.stream) {
          streamResponseStarted = true;
          const controller = new EventStreamController();
          completionStreamRef.current = controller;
          setCompletionStreaming(true);
          return new Promise<CompletionResponse>((resolve, reject) => {
            let aggregate: CompletionResponse = {
              id: createId('completion'),
              model: modelUid,
              choices: [{ index: 0, text: '', finish_reason: null }],
            };
            void postEventStreamFetcher<CompletionResponse>(
              {
                url: config.requestApi,
                data: body,
                options: {
                  onData: (chunk) => {
                    const nextChoice = chunk?.choices?.[0];
                    const nextText = stringValue(nextChoice?.text);
                    const currentText = stringValue(aggregate.choices[0]?.text);
                    aggregate = {
                      ...aggregate,
                      ...chunk,
                      choices: [
                        {
                          ...aggregate.choices[0],
                          ...nextChoice,
                          text: currentText + nextText,
                        },
                      ],
                    };
                    if (runTokenRef.current === runToken) {
                      setResult(aggregate);
                      setResultValues(values);
                    }
                  },
                  onError: (message) => reject(new Error(message)),
                  onEnd: () => {
                    if (completionStreamRef.current === controller) {
                      completionStreamRef.current = undefined;
                      setCompletionStreaming(false);
                    }
                    resolve(aggregate);
                  },
                },
              },
              controller
            );
          });
        }
        if (audioStreamSession) {
          const stream = await request.post<ReadableStream<Uint8Array<ArrayBuffer>>>(
            config.requestApi,
            body,
            {
              adapter: 'fetch',
              responseType: 'stream',
              noTimeout: true,
              signal: audioStreamSession.signal,
            }
          );

          if (!stream || typeof stream.getReader !== 'function') {
            throw new Error(t('runningModels.detail.audioStreamUnavailable'));
          }

          streamResponseStarted = true;
          return audioStreamSession.consume(stream, () => {
            if (runTokenRef.current === runToken) {
              setResult((previous: unknown) =>
                audioStreamSession.result(isAudioStreamResult(previous) ? previous.file : undefined)
              );
            }
          });
        }

        return request.post(config.requestApi, body, {
          ...(config.responseType ? { responseType: 'blob' as const } : {}),
          noTimeout: true,
        });
      });
      requestPromise
        .then((response) => {
          if (runTokenRef.current !== runToken) return;

          setLatencyMs(Math.round(performance.now() - startedAt));

          if (audioStreamSession) {
            const blob = response as Blob;
            const file = new File([blob], audioFileName(model.model_name, blob), {
              type: blob.type,
            });
            setResult(audioStreamSession.result(file));
            setResultValues(values);
            return;
          }

          if (response instanceof Blob && config.ability !== ModelAbility.ImageToMesh) {
            const blob = speechOptions?.pcmSampleRate
              ? pcmAudioToWav(response, speechOptions.pcmSampleRate, speechOptions.pcmChannels)
              : response;
            setResult(new File([blob], audioFileName(model.model_name, blob), { type: blob.type }));
          } else {
            setResult(response);
          }
          setResultValues(values);
        })
        .catch((error: unknown) => {
          if (audioStreamSession && runTokenRef.current === runToken) {
            if (audioStreamRef.current === audioStreamSession) {
              audioStreamRef.current = undefined;
            }
            audioStreamSession.dispose();
            setResult(undefined);
            setResultValues(undefined);
          }

          // HTTP errors are reported by the shared interceptor. Transform failures and
          // stream read failures happen outside that boundary.
          if (
            (!requestStarted || streamResponseStarted) &&
            !audioStreamSession?.signal.aborted &&
            runTokenRef.current === runToken
          ) {
            eventBus.emit(
              RequestEvents.SERVER_ERROR,
              error instanceof Error ? error.message : String(error)
            );
          }
        })
        .finally(() => {
          finished = true;

          if (activeRequestRef.current?.runToken === runToken) {
            activeRequestRef.current = undefined;
          }

          if (runTokenRef.current === runToken) {
            setLoading(false);
            setProgress(undefined);
            setProgressTiming(undefined);
          }
        });

      if (showLiveProgress && requestId) {
        void trackProgress(requestId, runToken, () => finished);
      }
    };
    const reset = () => {
      if (generation.enabled) {
        if (generation.busy) return;
        generation.reset();
      }
      abortActiveRequest();
      disposeAudioStream();
      disposeCompletionStream();
      runTokenRef.current += 1;
      form.resetFields();
      setResult(undefined);
      setResultValues(undefined);
      setLoading(false);
      setLatencyMs(undefined);
      setProgress(undefined);
      setProgressTiming(undefined);
    };

    useEffect(() => {
      return () => {
        abortActiveRequest();
        disposeAudioStream();
        disposeCompletionStream();
        runTokenRef.current += 1;
      };
    }, [abortActiveRequest, config.ability, disposeAudioStream, disposeCompletionStream, modelUid]);
    useImperativeHandle(ref, () => ({
      reset,
    }));
    const actionBar = (
      <div className="flex items-center gap-3">
        <Button
          type="submit"
          className="h-11 flex-1 rounded-full"
          loading={loading || generation.busy}
          disabled={generation.busy}
        >
          <Sparkles className={cn('size-4', (loading || generation.busy) && 'hidden')} />
          {config.submitLabelKey
            ? t(config.submitLabelKey)
            : config.submitLabel || t('runningModels.detail.generate')}
        </Button>
        <Button
          type="button"
          variant="secondary"
          size="icon"
          className="size-11 rounded-full"
          disabled={
            generation.busy ||
            (loading &&
              !config.showProgress &&
              audioStreamRef.current === undefined &&
              !completionStreaming)
          }
          onClick={reset}
          aria-label={t('runningModels.detail.reset')}
        >
          <RotateCcw className="size-4" />
        </Button>
      </div>
    );

    const hasMeshResult = config.ability === ModelAbility.ImageToMesh && result instanceof Blob;
    const renderResultHeader = (action?: ReactNode) => (
      <header className="flex shrink-0 items-center justify-between gap-2 border-b bg-card/80 p-4">
        <div className="flex min-w-0 items-center gap-3">
          <h3 className="text-base font-semibold">{t('runningModels.detail.results')}</h3>
          {job?.status === 'succeeded' && job.elapsed_seconds != null && (
            <span className="text-xs font-medium text-muted-foreground">
              {t('generations.duration')} {formatLatency(job.elapsed_seconds * 1000)}
            </span>
          )}
          {latencyMs !== undefined && !loading && (
            <span className="text-xs font-medium text-muted-foreground">
              {t('runningModels.detail.latency')} {formatLatency(latencyMs)}
            </span>
          )}
        </div>
        {action ??
          (showCopyResult && copyResultValue && !loading && (
            <Button
              type="button"
              variant="ghost"
              size="icon"
              className="size-8 rounded-full text-muted-foreground"
              aria-label={t('runningModels.detail.copyResult')}
              onClick={() => copyToClipboard(copyResultValue)}
            >
              <Copy className="size-4" />
            </Button>
          ))}
      </header>
    );

    return (
      <div className="grid flex-none grid-cols-1 gap-5 xl:min-h-80 xl:flex-1 xl:grid-cols-[400px_minmax(0,1fr)] xl:grid-rows-1">
        <section className="flex min-h-0 min-w-0 flex-col rounded-xl border bg-card shadow-sm">
          <div className="border-b px-4 py-3 shrink-0">
            <div className="flex items-center gap-3">
              <span className="flex size-8 items-center justify-center rounded-2xl bg-primary/10 text-primary">
                <Icon className="size-4" />
              </span>
              <h2 className="min-w-0 truncate text-lg font-semibold">
                {config.labelKey ? t(config.labelKey) : config.label}
              </h2>
            </div>
            {config.descriptionKey && (
              <p className="mt-2 text-xs leading-5 text-muted-foreground">
                {t(config.descriptionKey)}
              </p>
            )}
          </div>

          <Form
            form={form}
            initialValues={
              model.lightning_inference_steps !== undefined
                ? { ...initialValues, use_lightning: true, num_inference_steps: '' }
                : initialValues
            }
            onUserChange={generation.onUserChange}
            onFinish={submit}
            className="flex-1 min-h-0 flex flex-col"
          >
            <div className="min-h-0 flex-1 space-y-5 p-4 xl:overflow-y-auto">
              <FormPanel
                form={form}
                model={model}
                modelUid={modelUid}
                actions={config.ability === ModelAbility.Generate ? actionBar : undefined}
              />
              {config.ability !== ModelAbility.Generate && actionBar}
            </div>
          </Form>
        </section>

        <section
          className={cn(
            'relative flex min-h-0 min-w-0 flex-col overflow-hidden rounded-xl border bg-background shadow-sm',
            config.ability === ModelAbility.Embed && 'max-xl:max-h-[75dvh]'
          )}
        >
          {hasMeshResult ? (
            <MeshResultPanel blob={result} renderHeader={renderResultHeader} />
          ) : (
            <>
              {renderResultHeader(
                job && (job.status === 'running' || job.status === 'cancelling') ? (
                  <StopGeneration task={job} />
                ) : undefined
              )}
              <div
                className="min-h-0 min-w-0 flex-auto overflow-auto p-4"
                tabIndex={config.ability === ModelAbility.Embed ? 0 : undefined}
              >
                {generation.enabled && generation.loadError && (
                  <Button type="button" variant="outline" onClick={generation.refresh}>
                    {t('generations.retry')}
                  </Button>
                )}
                {job && !generation.busy ? (
                  <TaskOutput task={job} />
                ) : (
                  <ResultPanel
                    result={result}
                    values={resultValues}
                    loading={loading || generation.busy}
                    progress={job?.progress != null ? job.progress * 100 : progress}
                    progressTiming={job ? normalizeProgressTiming(job) : progressTiming}
                    ability={config.ability}
                  />
                )}
              </div>
            </>
          )}
        </section>
      </div>
    );
  }
);

CapabilityTaskPanel.displayName = 'CapabilityTaskPanel';

export default CapabilityTaskPanel;
