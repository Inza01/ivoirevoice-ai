"use client";

import { useEffect, useMemo, useRef, useState } from "react";

import { PrimaryButton, SecondaryButton } from "@/components/ui/button";
import { Icon } from "@/components/ui/icon";
import { LanguageSelector } from "@/components/ui/language-selector";
import { StatusBadge } from "@/components/ui/status-badge";
import { useI18n } from "@/i18n/provider";
import type {
  TranslationCapabilitiesResponse,
  TranslationCapability,
  TranslationResponse,
} from "@/lib/api/contracts";
import {
  ApiClientError,
  createApiClient,
  type IvoireVoiceApiClient,
  type PublicErrorCode,
} from "@/lib/api/client";
import { getLanguageName, type LanguageCode } from "@/lib/languages/registry";
import { consumeTranslationHandoff } from "@/lib/translation/handoff";

export type TranslationApi = Pick<
  IvoireVoiceApiClient,
  "createTranslation" | "listTranslationCapabilities"
>;

type TranslationExperienceProps = {
  client?: TranslationApi;
};

type ExperienceState = "idle" | "ready" | "processing" | "success" | "error";
type DiscoveryState = "loading" | "ready" | "error";

function usable(capability: TranslationCapability): boolean {
  return capability.status === "available" || capability.status === "experimental";
}

function errorCode(error: unknown): PublicErrorCode {
  return error instanceof ApiClientError ? error.code : "unexpected_response";
}

export function TranslationExperience({ client }: TranslationExperienceProps) {
  const { locale, messages } = useI18n();
  const api = useMemo(() => client ?? createApiClient(), [client]);
  const activeRequest = useRef<AbortController | null>(null);
  const resultRef = useRef<HTMLDivElement>(null);
  const errorRef = useRef<HTMLDivElement>(null);
  const [discovery, setDiscovery] = useState<DiscoveryState>("loading");
  const [discoveryAttempt, setDiscoveryAttempt] = useState(0);
  const [capabilities, setCapabilities] = useState<readonly TranslationCapability[]>([]);
  const [maxCharacters, setMaxCharacters] = useState(2000);
  const [sourceLanguage, setSourceLanguage] = useState<LanguageCode>("fr");
  const [targetLanguage, setTargetLanguage] = useState<LanguageCode>("en");
  const [sourceText, setSourceText] = useState("");
  const [result, setResult] = useState<TranslationResponse | null>(null);
  const [state, setState] = useState<ExperienceState>("idle");
  const [requestError, setRequestError] = useState<PublicErrorCode | null>(null);
  const [copyState, setCopyState] = useState<"idle" | "copied" | "error">("idle");

  useEffect(() => {
    const controller = new AbortController();
    let active = true;
    void api
      .listTranslationCapabilities(controller.signal)
      .then((response: TranslationCapabilitiesResponse) => {
        if (!active) return;
        const supported = response.capabilities.filter(usable);
        if (!supported.length) throw new Error("empty_translation_discovery");
        const handoff = consumeTranslationHandoff();
        const preferredSource =
          handoff && supported.some((item) => item.source_language === handoff.sourceLanguage)
            ? handoff.sourceLanguage
            : supported[0]!.source_language;
        const preferredTarget = supported.find(
          (item) => item.source_language === preferredSource,
        )!.target_language;
        setCapabilities(supported);
        setMaxCharacters(response.max_text_characters);
        setSourceLanguage(preferredSource);
        setTargetLanguage(preferredTarget);
        if (handoff) {
          setSourceText(handoff.text);
          setState("ready");
        }
        setDiscovery("ready");
      })
      .catch(() => {
        if (active && !controller.signal.aborted) setDiscovery("error");
      });
    return () => {
      active = false;
      controller.abort();
    };
  }, [api, discoveryAttempt]);

  useEffect(
    () => () => {
      activeRequest.current?.abort();
    },
    [],
  );

  useEffect(() => {
    if (state === "success") resultRef.current?.focus();
    if (state === "error") errorRef.current?.focus();
  }, [state]);

  const sourceCodes = Array.from(new Set(capabilities.map((item) => item.source_language)));
  const targetCapabilities = capabilities.filter((item) => item.source_language === sourceLanguage);
  const currentCapability = targetCapabilities.find(
    (item) => item.target_language === targetLanguage,
  );
  const reverseCapability = capabilities.find(
    (item) => item.source_language === targetLanguage && item.target_language === sourceLanguage,
  );
  const controlsDisabled = discovery !== "ready" || state === "processing";
  const canSubmit =
    Boolean(sourceText.trim() && currentCapability) &&
    sourceText.length <= maxCharacters &&
    !controlsDisabled;

  const resetResult = (nextText = sourceText) => {
    activeRequest.current?.abort();
    activeRequest.current = null;
    setResult(null);
    setRequestError(null);
    setCopyState("idle");
    setState(nextText.trim() ? "ready" : "idle");
  };

  const clear = () => {
    setSourceText("");
    resetResult("");
  };

  const swap = () => {
    if (!reverseCapability || controlsDisabled) return;
    const previousSource = sourceLanguage;
    setSourceLanguage(targetLanguage);
    setTargetLanguage(previousSource);
    setSourceText(result?.translated_text ?? sourceText);
    resetResult(result?.translated_text ?? sourceText);
  };

  const translate = async () => {
    if (!canSubmit) {
      setRequestError(
        sourceText.length > maxCharacters ? "text_too_long" : "translation_direction_unavailable",
      );
      setState("error");
      return;
    }
    activeRequest.current?.abort();
    const controller = new AbortController();
    activeRequest.current = controller;
    setResult(null);
    setRequestError(null);
    setCopyState("idle");
    setState("processing");
    try {
      const response = await api.createTranslation({
        text: sourceText,
        sourceLanguage,
        targetLanguage,
        signal: controller.signal,
      });
      if (controller.signal.aborted) return;
      if (
        response.status !== "completed" ||
        response.source_language !== sourceLanguage ||
        response.target_language !== targetLanguage
      ) {
        throw new ApiClientError("unexpected_response", 200, true);
      }
      setResult(response);
      setState("success");
    } catch (error) {
      if (controller.signal.aborted) return;
      setRequestError(errorCode(error));
      setState("error");
    } finally {
      if (activeRequest.current === controller) activeRequest.current = null;
    }
  };

  const copy = async () => {
    if (!result) return;
    try {
      await navigator.clipboard.writeText(result.translated_text);
      setCopyState("copied");
    } catch {
      setCopyState("error");
    }
  };

  const requestErrorMessage = (() => {
    switch (requestError) {
      case "network_error":
        return messages.errors.network;
      case "text_too_long":
      case "payload_too_large":
        return messages.errors.textTooLong;
      case "translation_direction_unavailable":
        return messages.errors.translationDirectionUnavailable;
      case "translation_provider_unavailable":
      case "service_unavailable":
        return messages.errors.translationProviderUnavailable;
      case "translation_timeout":
        return messages.errors.translationTimeout;
      case "translation_failed":
        return messages.errors.translationFailed;
      default:
        return messages.errors.generic;
    }
  })();

  const languageOptions = (codes: readonly LanguageCode[]) =>
    codes.map((code) => ({ code, label: getLanguageName(code, locale) }));

  return (
    <div className="page-shell">
      <p className="capability-note">{messages.translate.comingSoonNotice}</p>
      {discovery === "loading" ? (
        <p aria-live="polite" className="discovery-status" role="status">
          {messages.translate.discoveryLoading}
        </p>
      ) : null}
      {discovery === "error" ? (
        <div className="discovery-error" role="alert">
          <p>{messages.translate.discoveryError}</p>
          <SecondaryButton
            onClick={() => {
              setDiscovery("loading");
              setDiscoveryAttempt((value) => value + 1);
            }}
          >
            {messages.common.retry}
          </SecondaryButton>
        </div>
      ) : null}
      <div className="translate-grid">
        <section className="panel text-panel">
          <LanguageSelector
            disabled={controlsDisabled}
            id="source-language"
            label={messages.forms.sourceLanguage}
            onChange={(event) => {
              const nextSource = event.currentTarget.value as LanguageCode;
              const nextTarget = capabilities.find(
                (item) => item.source_language === nextSource,
              )?.target_language;
              setSourceLanguage(nextSource);
              if (nextTarget) setTargetLanguage(nextTarget);
              resetResult();
            }}
            options={languageOptions(sourceCodes)}
            value={sourceLanguage}
          />
          <label className="visually-hidden" htmlFor="source-text">
            {messages.forms.textToTranslate}
          </label>
          <textarea
            disabled={controlsDisabled}
            id="source-text"
            maxLength={maxCharacters}
            onChange={(event) => {
              const nextText = event.currentTarget.value;
              setSourceText(nextText);
              resetResult(nextText);
            }}
            placeholder={messages.translate.sourcePlaceholder}
            value={sourceText}
          />
          <p className="field-help">
            {sourceText.length}/{maxCharacters} {messages.translate.characterLimit}
          </p>
        </section>
        <div className="swap-control">
          <SecondaryButton
            aria-label={messages.translate.swapLanguages}
            disabled={!reverseCapability || controlsDisabled}
            onClick={swap}
          >
            <Icon name="translate" />
          </SecondaryButton>
        </div>
        <section className="panel text-panel">
          <LanguageSelector
            disabled={controlsDisabled || !targetCapabilities.length}
            id="target-language"
            label={messages.forms.targetLanguage}
            onChange={(event) => {
              setTargetLanguage(event.currentTarget.value as LanguageCode);
              resetResult();
            }}
            options={languageOptions(targetCapabilities.map((item) => item.target_language))}
            value={targetLanguage}
          />
          <label className="visually-hidden" htmlFor="target-text">
            {messages.forms.translationResult}
          </label>
          <textarea
            aria-live="polite"
            id="target-text"
            placeholder={messages.translate.targetPlaceholder}
            readOnly
            value={result?.translated_text ?? ""}
          />
          <div className="button-row">
            <PrimaryButton
              aria-busy={state === "processing"}
              disabled={!canSubmit}
              onClick={translate}
            >
              <Icon name="translate" />
              {state === "processing" ? messages.common.loading : messages.translate.action}
            </PrimaryButton>
            <SecondaryButton disabled={!result} onClick={copy}>
              <Icon name="copy" />
              {messages.common.copy}
            </SecondaryButton>
            <SecondaryButton disabled={!sourceText && !result} onClick={clear}>
              <Icon name="x" />
              {messages.common.clear}
            </SecondaryButton>
          </div>
        </section>
      </div>
      <div aria-live="polite" className="translation-feedback">
        {state === "processing" ? (
          <p role="status">{messages.translate.processingDescription}</p>
        ) : null}
        {state === "success" && result ? (
          <div className="translation-result-meta" ref={resultRef} tabIndex={-1}>
            <StatusBadge label={messages.status[result.reliability]} status={result.reliability} />
            <p>
              {messages.translate.providerLabel}: {result.provider_id} · {result.model} ·{" "}
              {new Intl.NumberFormat(locale, { maximumFractionDigits: 2 }).format(
                result.processing_seconds,
              )}{" "}
              s
            </p>
            {result.experimental ? <p>{messages.translate.experimentalNotice}</p> : null}
          </div>
        ) : null}
        {state === "error" ? (
          <div className="result-error" ref={errorRef} role="alert" tabIndex={-1}>
            <p>{requestErrorMessage}</p>
          </div>
        ) : null}
        {copyState === "copied" ? <p>{messages.translate.copySuccess}</p> : null}
        {copyState === "error" ? (
          <p className="field-error" role="alert">
            {messages.errors.copyFailed}
          </p>
        ) : null}
      </div>
      <p className="field-help translation-provider-note">{messages.translate.privacyNotice}</p>
    </div>
  );
}
