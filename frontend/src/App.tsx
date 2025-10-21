import { useState } from "react";
import axios from "axios";

export default function App() {
  const [text, setText] = useState("");
  const [translation, setTranslation] = useState("");
  const [direction, setDirection] = useState("");
  const [loading, setLoading] = useState(false);

  const handleTranslate = async () => {
    if (!text.trim()) return;

    setLoading(true);
    try {
      const res = await axios.post("/api/translate", { text });
      setTranslation(res.data.translation);
      setDirection(res.data.direction);
    } catch (err) {
      setTranslation("❌ Error connecting to API.");
      setDirection("");
    }
    setLoading(false);
  };

  return (
    <div className="min-h-screen bg-gray-900 text-white flex flex-col items-center justify-center px-4">
      <h1 className="text-3xl font-bold mb-6 text-blue-400">
        GGDich Transformer 🌐
      </h1>

      <textarea
        className="w-full max-w-xl h-32 p-3 rounded-md text-black focus:outline-none"
        placeholder="Nhập văn bản cần dịch..."
        value={text}
        onChange={(e) => setText(e.target.value)}
      />

      <button
        onClick={handleTranslate}
        className="mt-4 px-6 py-2 bg-blue-600 hover:bg-blue-700 rounded-lg transition"
        disabled={loading}
      >
        {loading ? "⏳ Đang dịch..." : "Dịch ngay"}
      </button>

      {translation && (
        <div className="mt-6 w-full max-w-xl bg-gray-800 p-4 rounded-md">
          <p className="text-sm text-gray-400 mb-2">
            Hướng dịch:{" "}
            <span className="font-semibold text-blue-400">{direction}</span>
          </p>
          <p className="text-lg leading-relaxed">{translation}</p>
        </div>
      )}
    </div>
  );
}
