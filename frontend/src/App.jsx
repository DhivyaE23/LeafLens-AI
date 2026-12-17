import { useEffect, useRef, useState } from "react";
import { getHistory, getModels, predictImage } from "./api";


function labelName(value) {
  return value
    .replaceAll("__", " - ")
    .replaceAll("_", " ")
    .replace(/^\w/, (letter) => letter.toUpperCase());
}


function App() {
  const inputRef = useRef(null);
  const [models, setModels] = useState([]);
  const [modelId, setModelId] = useState("plant");
  const [file, setFile] = useState(null);
  const [preview, setPreview] = useState("");
  const [result, setResult] = useState(null);
  const [history, setHistory] = useState([]);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");

  useEffect(() => {
    getModels().then(setModels).catch((reason) => setError(reason.message));
    getHistory().then(setHistory).catch(() => {});
  }, []);

  useEffect(() => {
    if (!file) {
      setPreview("");
      return;
    }
    const url = URL.createObjectURL(file);
    setPreview(url);
    return () => URL.revokeObjectURL(url);
  }, [file]);

  async function analyze() {
    if (!file) {
      setError("Choose a clear leaf image first.");
      return;
    }
    setLoading(true);
    setError("");
    setResult(null);
    try {
      const prediction = await predictImage(file, modelId);
      setResult(prediction);
      setHistory(await getHistory());
    } catch (reason) {
      setError(reason.message);
    } finally {
      setLoading(false);
    }
  }

  function selectFile(selected) {
    if (!selected) return;
    if (!selected.type.startsWith("image/")) {
      setError("Please select an image file.");
      return;
    }
    setFile(selected);
    setResult(null);
    setError("");
  }

  const selectedModel = models.find((model) => model.id === modelId);

  return (
    <main>
      <nav>
        <a className="brand" href="/">
          <span className="brand-mark">L</span>
          <span>LeafLens <b>AI</b></span>
        </a>
        <span className="local-pill">● Local inference</span>
      </nav>

      <section className="hero">
        <p className="eyebrow">AI-powered crop health</p>
        <h1>Know what your<br /><em>leaves are telling you.</em></h1>
        <p className="subtitle">
          Upload a leaf image for instant local AI diagnosis. No cloud API,
          subscription, or usage limit.
        </p>
      </section>

      <section className="workspace">
        <div className="panel upload-panel">
          <div className="panel-heading">
            <span>01</span>
            <div>
              <h2>Choose a model</h2>
              <p>{selectedModel?.description || "Loading model information..."}</p>
            </div>
          </div>
          <div className="model-tabs">
            {models.map((model) => (
              <button
                key={model.id}
                className={modelId === model.id ? "active" : ""}
                onClick={() => {
                  setModelId(model.id);
                  setResult(null);
                }}
              >
                {model.name}
                <small>{model.classes.length} classes</small>
              </button>
            ))}
          </div>

          <div
            className={`dropzone ${preview ? "has-preview" : ""}`}
            onClick={() => inputRef.current?.click()}
            onDragOver={(event) => event.preventDefault()}
            onDrop={(event) => {
              event.preventDefault();
              selectFile(event.dataTransfer.files[0]);
            }}
          >
            <input
              ref={inputRef}
              type="file"
              accept="image/*"
              hidden
              onChange={(event) => selectFile(event.target.files[0])}
            />
            {preview ? (
              <img src={preview} alt="Selected leaf" />
            ) : (
              <>
                <span className="upload-icon">↑</span>
                <strong>Drop your leaf image here</strong>
                <small>or click to browse · JPG, PNG, WEBP</small>
              </>
            )}
          </div>

          {error && <p className="error">{error}</p>}
          <button className="analyze" onClick={analyze} disabled={loading}>
            {loading ? "Analyzing..." : "Analyze leaf"}
            <span>→</span>
          </button>
        </div>

        <div className="panel result-panel">
          <div className="panel-heading">
            <span>02</span>
            <div>
              <h2>Diagnosis</h2>
              <p>Your result appears here.</p>
            </div>
          </div>
          {!result ? (
            <div className="empty-result">
              <div className="scan-ring"><span /></div>
              <p>Waiting for an image</p>
              <small>Upload a clear photo of a single leaf for the best result.</small>
            </div>
          ) : (
            <div className="diagnosis">
              <div className="diagnosis-label">Top prediction</div>
              <h3>{labelName(result.predicted_class)}</h3>
              {result.quality === "low" && (
                <p className="quality-warning">
                  Low confidence. Use a clear, close-up leaf photo and verify
                  with a plant-health professional.
                </p>
              )}
              <div className="confidence">
                <span>Confidence</span>
                <b>{Math.round(result.confidence * 100)}%</b>
              </div>
              <div className="bar">
                <span style={{ width: `${result.confidence * 100}%` }} />
              </div>
              <div className="alternatives">
                {result.top_predictions.map((item) => (
                  <div key={item.class_name}>
                    <span>{labelName(item.class_name)}</span>
                    <b>{Math.round(item.confidence * 100)}%</b>
                  </div>
                ))}
              </div>
            </div>
          )}
        </div>
      </section>

      {history.length > 0 && (
        <section className="history">
          <h2>Recent scans</h2>
          <div>
            {history.slice(0, 5).map((item) => (
              <article key={item.id}>
                <span>{item.model_id}</span>
                <b>{labelName(item.predicted_class)}</b>
                <small>{Math.round(item.confidence * 100)}% · {item.created_at}</small>
              </article>
            ))}
          </div>
        </section>
      )}

      <footer>
        <p>LeafLens AI · Runs entirely on your machine</p>
        <p>AI predictions are informational and not a replacement for expert advice.</p>
      </footer>
    </main>
  );
}


export default App;
