import { Platform } from 'react-native';

// Build the multipart body for a video upload.
// Never set Content-Type on the request yourself: fetch has to generate the
// multipart boundary, and a manual header drops it (the server then rejects
// the body with 400 "Missing boundary in multipart").
export async function videoFormData(uri: string, name: string): Promise<FormData> {
  const formData = new FormData();
  if (Platform.OS === 'web') {
    // Browsers stringify the RN {uri, name, type} object; upload the real blob.
    const blob = await (await fetch(uri)).blob();
    formData.append('file', blob, name);
  } else {
    formData.append('file', { uri, name, type: 'video/mp4' } as any);
  }
  return formData;
}
