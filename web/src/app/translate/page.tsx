"use client";

import { PageHeader } from "@/components/layout/page-header";
import { TranslationExperience } from "@/components/translation/translation-experience";
import { useI18n } from "@/i18n/provider";

export default function TranslatePage() {
  const { messages } = useI18n();

  return (
    <>
      <PageHeader
        description={messages.translate.description}
        eyebrow={messages.translate.eyebrow}
        status="experimental"
        statusLabel={messages.status.experimental}
        title={messages.translate.title}
      />
      <TranslationExperience />
    </>
  );
}
