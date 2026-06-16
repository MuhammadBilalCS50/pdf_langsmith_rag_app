import { useState } from 'react';

const API_BASE = 'http://127.0.0.1:8000';

export default function App() {
  const [file, setFile] = useState(null);
  const [question, setQuestion] = useState('');
  const [topK, setTopK] = useState(4);
  const [uploadResult, setUploadResult] = useState(null);
  const [answerResult, setAnswerResult] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState('');

  async function uploadPdf() {
    if (!file) {
      setError('Please select a PDF first.');
      return;
    }
    setLoading(true);
    setError('');
    setUploadResult(null);

    const formData = new FormData();
    formData.append('file', file);

    try {
      const response = await fetch(`${API_BASE}/upload-pdf`, {
        method: 'POST',
        body: formData,
      });
      const data = await response.json();
      if (!response.ok) throw new Error(data.detail || 'Upload failed');
      setUploadResult(data);
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  }

  async function askQuestion() {
    if (!question.trim()) {
      setError('Please write a question.');
      return;
    }
    setLoading(true);
    setError('');
    setAnswerResult(null);

    try {
      const response = await fetch(`${API_BASE}/ask`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ question, top_k: Number(topK) }),
      });
      const data = await response.json();
      if (!response.ok) throw new Error(data.detail || 'Question failed');
      setAnswerResult(data);
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  }

  return (
    <main className="page">
      <section className="card">
        <h1>PDF RAG with LangSmith Tracing</h1>
        <p className="subtitle">
          Upload a PDF, index it into ChromaDB, then ask questions using LangChain + OpenAI.
        </p>

        <div className="field">
          <label>PDF file</label>
          <input type="file" accept="application/pdf" onChange={(e) => setFile(e.target.files?.[0] || null)} />
        </div>

        <button onClick={uploadPdf} disabled={loading}>
          {loading ? 'Processing...' : 'Upload & Index PDF'}
        </button>

        {uploadResult && (
          <pre className="result">{JSON.stringify(uploadResult, null, 2)}</pre>
        )}
      </section>

      <section className="card">
        <h2>Ask a question</h2>

        <div className="field">
          <label>Question</label>
          <textarea
            rows="4"
            value={question}
            placeholder="Example: Summarize the main points of this document."
            onChange={(e) => setQuestion(e.target.value)}
          />
        </div>

        <div className="field small-field">
          <label>Top K chunks</label>
          <input
            type="number"
            min="1"
            max="10"
            value={topK}
            onChange={(e) => setTopK(e.target.value)}
          />
        </div>

        <button onClick={askQuestion} disabled={loading}>
          {loading ? 'Thinking...' : 'Ask'}
        </button>

        {error && <p className="error">{error}</p>}

        {answerResult && (
          <div className="answer">
            <h3>Answer</h3>
            <p>{answerResult.answer}</p>

            <h3>Retrieved Sources</h3>
            {answerResult.sources.map((source) => (
              <div className="source" key={source.source_number}>
                <strong>[Source {source.source_number}]</strong> {source.file}, page {source.page}
                <p>{source.preview}...</p>
              </div>
            ))}

            <h3>LangSmith</h3>
            <pre className="result">{JSON.stringify(answerResult.langsmith, null, 2)}</pre>
          </div>
        )}
      </section>
    </main>
  );
}
