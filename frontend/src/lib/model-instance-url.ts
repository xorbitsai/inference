import { SHELL_ROUTE_PARAM } from './route-params';

export function modelServiceHref(modelUid: string) {
  return `/model-services?model_uid=${encodeURIComponent(modelUid)}`;
}

export function runningModelDetailHref(modelUid: string) {
  const uid = encodeURIComponent(modelUid);
  return modelUid.includes('/')
    ? `/running-model/${SHELL_ROUTE_PARAM}?model_uid=${uid}`
    : `/running-model/${uid}`;
}

export function modelInstanceUrl(modelUid: string, suffix = '', query = '') {
  const uid = encodeURIComponent(modelUid);
  if (modelUid.includes('/')) {
    return `/v1/model-instances${suffix}?model_uid=${uid}${query ? `&${query}` : ''}`;
  }
  return `/v1/models/${uid}${suffix}${query ? `?${query}` : ''}`;
}
