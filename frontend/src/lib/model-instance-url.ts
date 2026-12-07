export function modelInstanceUrl(modelUid: string, suffix = '', query = '') {
  const uid = encodeURIComponent(modelUid);
  if (modelUid.includes('/')) {
    return `/v1/model-instances${suffix}?model_uid=${uid}${query ? `&${query}` : ''}`;
  }
  return `/v1/models/${uid}${suffix}${query ? `?${query}` : ''}`;
}
