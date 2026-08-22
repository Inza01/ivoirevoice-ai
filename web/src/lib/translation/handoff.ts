import { isLanguageCode, type LanguageCode } from "@/lib/languages/registry";

export const TRANSCRIPTION_HANDOFF_KEY = "ivoirevoice:translation-handoff:v1";
const HANDOFF_TEXT_LIMIT = 10_000;

export type TranslationHandoff = {
  readonly sourceLanguage: LanguageCode;
  readonly text: string;
};

export function storeTranslationHandoff(value: TranslationHandoff): boolean {
  const text = value.text.trim();
  if (!text || text.length > HANDOFF_TEXT_LIMIT) return false;
  try {
    sessionStorage.setItem(
      TRANSCRIPTION_HANDOFF_KEY,
      JSON.stringify({ sourceLanguage: value.sourceLanguage, text }),
    );
    return true;
  } catch {
    return false;
  }
}

export function consumeTranslationHandoff(): TranslationHandoff | null {
  let serialized: string | null = null;
  try {
    serialized = sessionStorage.getItem(TRANSCRIPTION_HANDOFF_KEY);
    sessionStorage.removeItem(TRANSCRIPTION_HANDOFF_KEY);
  } catch {
    return null;
  }
  if (!serialized) return null;
  try {
    const value: unknown = JSON.parse(serialized);
    if (typeof value !== "object" || value === null) return null;
    const candidate = value as Record<string, unknown>;
    const sourceLanguage = String(candidate.sourceLanguage);
    if (
      !isLanguageCode(sourceLanguage) ||
      typeof candidate.text !== "string" ||
      !candidate.text.trim() ||
      candidate.text.length > HANDOFF_TEXT_LIMIT
    ) {
      return null;
    }
    return {
      sourceLanguage,
      text: candidate.text.trim(),
    };
  } catch {
    return null;
  }
}
