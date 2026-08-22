import { afterEach, describe, expect, it } from "vitest";

import {
  TRANSCRIPTION_HANDOFF_KEY,
  consumeTranslationHandoff,
  storeTranslationHandoff,
} from "@/lib/translation/handoff";

afterEach(() => window.sessionStorage.clear());

describe("translation handoff", () => {
  it("consumes valid text exactly once without placing it in a URL", () => {
    expect(storeTranslationHandoff({ sourceLanguage: "fr", text: "synthetic source" })).toBe(true);
    expect(consumeTranslationHandoff()).toEqual({
      sourceLanguage: "fr",
      text: "synthetic source",
    });
    expect(consumeTranslationHandoff()).toBeNull();
  });

  it("deletes malformed or oversized handoffs", () => {
    window.sessionStorage.setItem(TRANSCRIPTION_HANDOFF_KEY, '{"sourceLanguage":"bad"}');
    expect(consumeTranslationHandoff()).toBeNull();
    expect(window.sessionStorage.getItem(TRANSCRIPTION_HANDOFF_KEY)).toBeNull();
    expect(storeTranslationHandoff({ sourceLanguage: "fr", text: "x".repeat(10_001) })).toBe(false);
  });
});
