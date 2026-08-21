import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, vi } from "vitest";

import {
  TranslationExperience,
  type TranslationApi,
} from "@/components/translation/translation-experience";
import { I18nProvider } from "@/i18n/provider";
import { ApiClientError } from "@/lib/api/client";
import type { TranslationResponse } from "@/lib/api/contracts";
import { storeTranslationHandoff } from "@/lib/translation/handoff";

const capabilities = {
  capabilities: [
    {
      provider_id: "nllb_provider",
      source_language: "fr" as const,
      status: "experimental" as const,
      target_language: "en" as const,
    },
    {
      provider_id: "nllb_provider",
      source_language: "en" as const,
      status: "experimental" as const,
      target_language: "fr" as const,
    },
    {
      provider_id: "nllb_provider",
      source_language: "dyu" as const,
      status: "experimental" as const,
      target_language: "fr" as const,
    },
  ],
  max_text_characters: 50,
};

const completed: TranslationResponse = {
  experimental: true,
  id: "translation_123",
  model: "facebook/nllb-public",
  processing_seconds: 0.4,
  provider_id: "nllb_provider",
  reliability: "experimental",
  source_language: "fr",
  status: "completed",
  target_language: "en",
  translated_text: "synthetic translated result",
};

afterEach(() => {
  vi.restoreAllMocks();
  Reflect.deleteProperty(navigator, "clipboard");
  window.sessionStorage.clear();
});

function client(overrides: Partial<TranslationApi> = {}): TranslationApi {
  return {
    createTranslation: vi.fn(async () => completed),
    listTranslationCapabilities: vi.fn(async () => capabilities),
    ...overrides,
  };
}

function renderExperience(api = client()) {
  return render(
    <I18nProvider initialLocale="fr">
      <TranslationExperience client={api} />
    </I18nProvider>,
  );
}

describe("TranslationExperience", () => {
  it("discovers exact source and target choices and swaps only a supported reverse pair", async () => {
    renderExperience();
    const source = await screen.findByLabelText("Langue source");
    const target = screen.getByLabelText("Langue cible");
    expect(source).toHaveValue("fr");
    expect(target).toHaveValue("en");

    fireEvent.click(screen.getByRole("button", { name: "Inverser les langues" }));
    expect(source).toHaveValue("en");
    expect(target).toHaveValue("fr");
  });

  it("shows loading, a completed result, provider metadata and experimental status", async () => {
    let resolve!: (value: TranslationResponse) => void;
    const pending = new Promise<TranslationResponse>((done) => {
      resolve = done;
    });
    const createTranslation = vi.fn<TranslationApi["createTranslation"]>(() => pending);
    renderExperience(client({ createTranslation }));
    const input = await screen.findByLabelText("Texte à traduire");
    fireEvent.change(input, { target: { value: "synthetic source" } });
    fireEvent.click(screen.getByRole("button", { name: "Traduire" }));
    expect(screen.getByRole("button", { name: "Chargement en cours" })).toBeDisabled();
    resolve(completed);

    expect(await screen.findByDisplayValue("synthetic translated result")).toBeInTheDocument();
    expect(screen.getByText("Expérimental")).toBeInTheDocument();
    expect(screen.getByText(/nllb_provider/)).toHaveTextContent("facebook/nllb-public");
    expect(createTranslation).toHaveBeenCalledWith(
      expect.objectContaining({
        sourceLanguage: "fr",
        targetLanguage: "en",
        text: "synthetic source",
      }),
    );
  });

  it("copies and clears only the public translation result", async () => {
    const writeText = vi.fn(async () => undefined);
    Object.defineProperty(navigator, "clipboard", {
      configurable: true,
      value: { writeText },
    });
    renderExperience();
    const input = await screen.findByLabelText("Texte à traduire");
    fireEvent.change(input, { target: { value: "synthetic source" } });
    fireEvent.click(screen.getByRole("button", { name: "Traduire" }));
    await screen.findByDisplayValue("synthetic translated result");
    fireEvent.click(screen.getByRole("button", { name: "Copier" }));
    await waitFor(() => expect(writeText).toHaveBeenCalledWith("synthetic translated result"));
    expect(screen.getByText("Traduction copiée.")).toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: "Effacer" }));
    expect(input).toHaveValue("");
    expect(screen.getByLabelText("Résultat traduit")).toHaveValue("");
  });

  it("maps a provider error without exposing its upstream message", async () => {
    const failure = new ApiClientError("translation_provider_unavailable", 503, true);
    renderExperience(client({ createTranslation: vi.fn(async () => Promise.reject(failure)) }));
    const input = await screen.findByLabelText("Texte à traduire");
    fireEvent.change(input, { target: { value: "synthetic source" } });
    fireEvent.click(screen.getByRole("button", { name: "Traduire" }));
    const alert = await screen.findByRole("alert");
    expect(alert).toHaveTextContent("Le fournisseur de traduction est indisponible.");
    expect(alert).not.toHaveTextContent("/home/");
  });

  it("consumes a transcription handoff and never renders it in a URL", async () => {
    storeTranslationHandoff({ sourceLanguage: "dyu", text: "synthetic handoff" });
    renderExperience();
    expect(await screen.findByLabelText("Texte à traduire")).toHaveValue("synthetic handoff");
    expect(screen.getByLabelText("Langue source")).toHaveValue("dyu");
    expect(window.sessionStorage.length).toBe(0);
  });
});
