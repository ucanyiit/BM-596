import { MetadataStats } from "./components/MetadataStats";
import { ResultPanel } from "./components/ResultPanel";
import { SearchForm } from "./components/SearchForm";
import { useSearchPage } from "./hooks/useSearchPage";

export default function App() {
  const page = useSearchPage();

  return (
    <div className="min-h-screen bg-base-200">
      <main className="w-full max-w-none space-y-4 px-6 py-4">
        <MetadataStats metadata={page.metadata} />

        <SearchForm
          topics={page.topics}
          selectedTopicId={page.selectedTopicId}
          selectedTopic={page.selectedTopic}
          query={page.query}
          onQueryChange={page.setQuery}
          onTopicChange={page.handleTopicChange}
          controls={page.controls}
          onControlsChange={page.setControls}
          llmModels={page.llmModels}
          llmModelProviders={page.llmModelProviders}
          metadataLoading={page.metadataLoading}
          metadataReady={page.metadataReady}
          metadata={page.metadata}
          loading={page.search.loading}
          errors={page.errors}
          onToggleLlmModel={page.toggleLlmModel}
          onSubmit={page.search.handleSubmit}
        />

        <section className="w-full">
          <ResultPanel
            queryHeading={page.search.effectiveQuery}
            topicId={page.panel.topicId}
            loading={page.search.loading}
            skeletonRows={page.panel.skeletonRows}
            relevantDocnos={page.panel.relevantDocnos}
            results={page.panel.results}
            requestedLlmModels={page.panel.requestedLlmModels}
          />
        </section>
      </main>
    </div>
  );
}
