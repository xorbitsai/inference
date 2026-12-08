'use client';

import { ListChecks, Plus, Trash2 } from 'lucide-react';

import { Button } from '@/components/ui/button';
import { FileUpload } from '@/components/ui/file-upload';
import { useFormContext } from '@/components/ui/form';
import { FormField } from '@/components/ui/form-field';
import { FormList } from '@/components/ui/form-list';
import { Input } from '@/components/ui/input';
import { Segmented } from '@/components/ui/segmented';
import { Textarea } from '@/components/ui/textarea';
import { ModelAbility, ModelType } from '@/constants';
import { useI18n } from '@/contexts/i18n-context';
import { useWatch } from '@/hooks/use-form';
import type { FormInstance } from '@/types/form';
import type { RunningModelDetail } from '@/types/services';

import type { CapabilityConfig, CapabilityFormProps, CapabilityResultProps } from '../types';
import { fileToDataUrl, firstUpload, isRecord, stringValue } from '../utils';
import { ResultPanels } from './result-panels';

type QuestionType = 'choice' | 'noul' | 'score';

interface QuestionDraft {
  name: string;
  type: QuestionType;
  instructions: string;
  criteria: string;
}

const emptyQuestion: QuestionDraft = {
  name: '',
  type: 'choice',
  instructions: '',
  criteria: '',
};
const exampleState = 'My order was charged twice. Please refund the duplicate charge.';
const exampleQuestions: QuestionDraft[] = [
  {
    name: 'team',
    type: 'choice',
    instructions: 'Which team should handle this request?',
    criteria: 'billing\nshipping',
  },
  {
    name: 'refund',
    type: 'noul',
    instructions: 'Did the customer ask for a refund?',
    criteria: '',
  },
  {
    name: 'urgency',
    type: 'score',
    instructions: 'How urgent is the issue?',
    criteria: 'low\nhigh',
  },
];
const maxQuestions = 64;
const maxImageBytes = 16 * 1024 * 1024;
const imageTypes = ['image/png', 'image/jpeg', 'image/webp'];
const decisionLabel = 'runningModels.detail.decision';

function criteriaLines(value: unknown) {
  return stringValue(value)
    .split('\n')
    .map((line) => line.trim())
    .filter(Boolean);
}

function buildQuestions(drafts: QuestionDraft[]) {
  return Object.fromEntries(
    drafts.map(({ name, type, instructions, criteria }) => [
      name.trim(),
      {
        type,
        instructions: instructions.trim(),
        ...(type !== 'noul' ? { criteria: criteriaLines(criteria) } : {}),
      },
    ])
  );
}

function acceptsDecisionImage(model: RunningModelDetail) {
  return (
    model.model_type === ModelType.Decision && model.model_ability.includes(ModelAbility.Vision)
  );
}

function isStructuredState(value: unknown) {
  try {
    const parsed: unknown = JSON.parse(stringValue(value));
    return Array.isArray(parsed) || isRecord(parsed);
  } catch {
    return false;
  }
}

function QuestionFields({ form, index }: { form: FormInstance; index: number }) {
  const { t } = useI18n();
  const kind = useWatch(['questions', index, 'type'], form);
  const options = (['choice', 'noul', 'score'] as const).map((value) => ({
    label: t(`${decisionLabel}.${value}`),
    value,
  }));

  return (
    <>
      <div className="space-y-3">
        <FormField
          name={['questions', index, 'name']}
          label={t(`${decisionLabel}.questionName`)}
          rules={[
            {
              validator: (value) => {
                const name = stringValue(value).trim();
                const questions: QuestionDraft[] = form.getFieldValue('questions');
                return Boolean(
                  name &&
                  name.length <= 100 &&
                  questions.every(
                    (question, other) =>
                      other === index || stringValue(question.name).trim() !== name
                  )
                );
              },
              message: t(`${decisionLabel}.questionNameError`),
            },
          ]}
        >
          <Input maxLength={100} aria-label={t(`${decisionLabel}.questionName`)} />
        </FormField>
        <FormField name={['questions', index, 'type']} label={t(`${decisionLabel}.questionType`)}>
          <Segmented options={options} />
        </FormField>
      </div>
      <FormField
        name={['questions', index, 'instructions']}
        label={t(`${decisionLabel}.instructions`)}
        rules={[
          {
            validator: (value) => Boolean(stringValue(value).trim()),
            message: t(`${decisionLabel}.instructionsRequired`),
          },
        ]}
      >
        <Textarea rows={2} aria-label={t(`${decisionLabel}.instructions`)} />
      </FormField>
      {kind !== 'noul' && (
        <FormField
          name={['questions', index, 'criteria']}
          label={t(`${decisionLabel}.${kind === 'score' ? 'scoreLevels' : 'choiceOptions'}`)}
          placeholder={t(`${decisionLabel}.onePerLine`)}
          rules={[
            {
              validator: (value) => {
                const items = criteriaLines(value);
                return kind === 'score'
                  ? items.length >= 2 && items.length <= 10
                  : items.length >= 2 && items.length <= 26 && new Set(items).size === items.length;
              },
              message: t(`${decisionLabel}.${kind === 'score' ? 'scoreError' : 'choiceError'}`),
            },
          ]}
        >
          <Textarea
            rows={3}
            aria-label={t(`${decisionLabel}.${kind === 'score' ? 'scoreLevels' : 'choiceOptions'}`)}
          />
        </FormField>
      )}
    </>
  );
}

function DecisionForm({ form, model }: CapabilityFormProps) {
  const { t } = useI18n();
  const { clearFieldState } = useFormContext();
  const inputFormat = useWatch('stateFormat', form);
  const structured = inputFormat === 'json';

  return (
    <>
      <div className="flex flex-wrap items-end justify-between gap-2">
        <FormField name="stateFormat" label={t(`${decisionLabel}.stateFormat`)}>
          <Segmented
            options={[
              { value: 'text', label: t(`${decisionLabel}.text`) },
              { value: 'json', label: 'JSON' },
            ]}
          />
        </FormField>
        <Button
          type="button"
          variant="outline"
          size="sm"
          onClick={() => {
            form.setFieldsValue({
              stateFormat: 'text',
              state: exampleState,
              questions: exampleQuestions,
            });
            clearFieldState('state');
            clearFieldState('questions');
          }}
        >
          {t(`${decisionLabel}.loadExample`)}
        </Button>
      </div>
      <FormField
        name="state"
        label={t(`${decisionLabel}.state`)}
        placeholder={structured ? '{"message": "..."}' : undefined}
        rules={
          structured
            ? [{ validator: isStructuredState, message: t(`${decisionLabel}.stateError`) }]
            : []
        }
      >
        <Textarea rows={4} aria-label={t(`${decisionLabel}.state`)} />
      </FormField>
      {acceptsDecisionImage(model) && (
        <FormField name="image">
          <FileUpload
            accept={imageTypes.join(',')}
            label={t(`${decisionLabel}.image`)}
            description={t(`${decisionLabel}.imageLimit`)}
            validateFile={(file) => {
              if (!imageTypes.includes(file.type) || file.size === 0 || file.size > maxImageBytes) {
                throw new Error(t(`${decisionLabel}.imageLimit`));
              }
            }}
          />
        </FormField>
      )}
      <FormList<QuestionDraft>
        name="questions"
        label={t(`${decisionLabel}.questions`)}
        renderAction={({ fields, add }) => (
          <Button
            type="button"
            variant="outline"
            size="sm"
            disabled={fields.length >= maxQuestions}
            onClick={() => add({ ...emptyQuestion })}
          >
            <Plus />
            {t(`${decisionLabel}.addQuestion`)}
          </Button>
        )}
      >
        {({ fields, remove }) => (
          <div className="space-y-3">
            {fields.map(({ name, key }) => (
              <div key={key} className="relative space-y-3 rounded-lg border p-3">
                {fields.length > 1 && (
                  <Button
                    type="button"
                    variant="ghost"
                    size="icon"
                    className="absolute right-2 top-2 size-6 text-muted-foreground hover:text-destructive"
                    aria-label={t(`${decisionLabel}.removeQuestion`, { index: name + 1 })}
                    onClick={() => remove(name)}
                  >
                    <Trash2 />
                  </Button>
                )}
                <QuestionFields form={form} index={name} />
              </div>
            ))}
          </div>
        )}
      </FormList>
    </>
  );
}

function DecisionResult(props: CapabilityResultProps) {
  const { t } = useI18n();
  const { result } = props;
  const answers = isRecord(result) ? result.answers : undefined;
  if (!isRecord(answers)) return <ResultPanels.Universal {...props} />;

  const percent = (value: number) =>
    value.toLocaleString(undefined, { style: 'percent', maximumFractionDigits: 2 });

  return (
    <div className="space-y-3">
      {Object.entries(answers).map(([name, answer]) => {
        if (!isRecord(answer)) return null;
        const { choice, score, noul, confidence, probabilities, legend } = answer;
        return (
          <section key={name} className="space-y-2 break-words rounded-lg border p-3 text-sm">
            <h3 className="font-semibold">{name}</h3>
            {typeof choice === 'string' && <p>{choice}</p>}
            {typeof score === 'number' && (
              <p>
                {t(`${decisionLabel}.score`)}:{' '}
                {score.toLocaleString(undefined, { maximumFractionDigits: 4 })}
              </p>
            )}
            {typeof noul === 'number' && (
              <p>
                {t(`${decisionLabel}.yesProbability`)}: {percent(noul)}
              </p>
            )}
            {typeof confidence === 'number' && (
              <p className="text-muted-foreground">
                {t(`${decisionLabel}.confidence`)}: {percent(confidence)}
              </p>
            )}
            {isRecord(probabilities) && (
              <dl className="space-y-1 border-t pt-2 text-muted-foreground">
                {Object.entries(probabilities).map(([label, value]) =>
                  typeof value === 'number' ? (
                    <div key={label} className="flex justify-between gap-2">
                      <dt>{isRecord(legend) ? stringValue(legend[label], label) : label}</dt>
                      <dd className="tabular-nums">{percent(value)}</dd>
                    </div>
                  ) : null
                )}
              </dl>
            )}
          </section>
        );
      })}
      <details className="rounded-lg border p-3 text-sm">
        <summary className="cursor-pointer font-medium">
          {t(`${decisionLabel}.rawResponse`)}
        </summary>
        <div className="mt-2">
          <ResultPanels.Universal {...props} />
        </div>
      </details>
    </div>
  );
}

export const decisionCapability: CapabilityConfig = {
  ability: ModelAbility.Decision,
  label: 'Decision',
  labelKey: 'launchModel.decision',
  icon: ListChecks,
  requestApi: '/v1/systemone',
  submitLabelKey: `${decisionLabel}.submit`,
  initialValues: {
    stateFormat: 'text',
    state: '',
    questions: [emptyQuestion],
    image: [],
  },
  formPanel: DecisionForm,
  resultPanel: DecisionResult,
  transformValues: async ({ modelUid, model, values }) => {
    const state = stringValue(values.state);
    const image = acceptsDecisionImage(model) ? firstUpload(values, 'image') : undefined;
    return {
      model: modelUid,
      state: values.stateFormat === 'json' ? JSON.parse(state) : state,
      questions: buildQuestions(values.questions),
      ...(image ? { images: [await fileToDataUrl(image.file)] } : {}),
    };
  },
  codeExample: {
    method: 'POST',
    contentType: 'json',
    fields: [
      { key: 'model', required: true },
      { key: 'state', value: exampleState, required: true },
      {
        key: 'questions',
        required: true,
        value: buildQuestions(exampleQuestions),
      },
    ],
  },
};
