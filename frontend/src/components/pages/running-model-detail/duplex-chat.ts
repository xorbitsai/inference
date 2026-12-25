export interface DuplexMessage {
  id: number;
  role: 'user' | 'assistant';
  text: string;
  seconds: number;
  levels?: number[];
}

// The two speakers can overlap. Associate deltas with their own open message,
// even if another voice or a typed message has appeared in the meantime.
export class DuplexChat {
  private id = 0;
  private reply?: DuplexMessage;
  private voice?: DuplexMessage;
  private silence = 0;
  private messages: DuplexMessage[] = [];

  constructor(private update: (messages: DuplexMessage[]) => void) {}

  private publish(message: DuplexMessage) {
    const next = this.messages.slice();
    const index = next.findIndex((item) => item.id === message.id);
    if (index < 0) next.push(message);
    else next[index] = message;
    this.messages = next.length > 200 ? next.slice(-200) : next;
    this.update(this.messages);
  }

  send(text: string) {
    this.publish({ id: ++this.id, role: 'user', text, seconds: 0 });
  }

  // Level detection is for drawing voice messages only. Never gate audio sent
  // to the model and never retain microphone audio or invent a transcription.
  microphone(rms: number, elapsed: number) {
    if (rms < 0.005) {
      this.silence += elapsed;
      if (this.silence >= 0.6) this.voice = undefined;
      return;
    }
    const voice = this.voice;
    this.voice = {
      id: voice?.id ?? ++this.id,
      role: 'user',
      text: '',
      seconds: (voice ? voice.seconds + this.silence : 0) + elapsed,
      levels: [...(voice?.levels ?? []), rms].slice(-32),
    };
    this.silence = 0;
    this.publish(this.voice);
  }

  append(text: string, seconds: number) {
    this.reply = {
      id: this.reply?.id ?? ++this.id,
      role: 'assistant',
      text: ((this.reply?.text ?? '') + text).slice(-16000),
      seconds: (this.reply?.seconds ?? 0) + seconds,
    };
    this.publish(this.reply);
  }

  endReply() {
    this.reply = undefined;
  }

  clear() {
    this.messages = [];
    this.voice = undefined;
    this.silence = 0;
    this.endReply();
    this.update([]);
  }
}
