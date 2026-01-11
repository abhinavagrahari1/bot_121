"use client";

import React, { useState, useEffect } from "react";
import { ChatMessage, SearchType } from "@/types";
import { SourceAttributionSidebar } from "./SourceAttribution/SourceAttributionSidebar";
import { sendChatMessage, getConversation } from "@/lib/api";

const CONVERSATION_ID_KEY = "medical_chatbot_conversation_id";

export const ChatInterface: React.FC = () => {
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [input, setInput] = useState("");
  const [isLoading, setIsLoading] = useState(false);
  const [showSourceAttribution, setShowSourceAttribution] = useState(false);
  const [currentSourceAttribution, setCurrentSourceAttribution] = useState<any[]>([]);
  const [conversationId, setConversationId] = useState<string | null>(null);
  const [searchType, setSearchType] = useState<SearchType>("openai");
  const [selectedImage, setSelectedImage] = useState<string | null>(null);
  const [imageType, setImageType] = useState<"image" | "pdf">("image");
  const fileInputRef = React.useRef<HTMLInputElement>(null);

  // Initialize conversation ID
  useEffect(() => {
    const generateUUID = () => {
      return 'xxxxxxxx-xxxx-4xxx-yxxx-xxxxxxxxxxxx'.replace(/[xy]/g, function(c) {
        const r = Math.random() * 16 | 0;
        const v = c === 'x' ? r : (r & 0x3 | 0x8);
        return v.toString(16);
      });
    };
    
    const storedId = localStorage.getItem(CONVERSATION_ID_KEY);
    if (storedId) {
      setConversationId(storedId);
    } else {
      const newId = typeof crypto !== 'undefined' && crypto.randomUUID 
        ? crypto.randomUUID() 
        : generateUUID();
      setConversationId(newId);
      localStorage.setItem(CONVERSATION_ID_KEY, newId);
    }
  }, []);

  // Save conversation ID to localStorage whenever it changes
  useEffect(() => {
    if (conversationId) {
      localStorage.setItem(CONVERSATION_ID_KEY, conversationId);
    }
  }, [conversationId]);

  const handleImageSelect = (event: React.ChangeEvent<HTMLInputElement>) => {
    const file = event.target.files?.[0];
    if (!file) return;

    // Check file type
    const isPDF = file.type === "application/pdf" || file.name.toLowerCase().endsWith(".pdf");
    const isImage = file.type.startsWith("image/") || /\.(jpg|jpeg|png|gif|webp)$/i.test(file.name);

    if (!isPDF && !isImage) {
      alert("Please select an image (JPG, PNG, GIF, WebP) or PDF file");
      return;
    }

    setImageType(isPDF ? "pdf" : "image");

    // Convert to base64
    const reader = new FileReader();
    reader.onload = (e) => {
      const base64String = e.target?.result as string;
      // Remove data URL prefix if present
      const base64 = base64String.includes(",") 
        ? base64String.split(",")[1] 
        : base64String;
      setSelectedImage(base64);
    };
    reader.onerror = () => {
      alert("Error reading file. Please try again.");
    };
    
    reader.readAsDataURL(file);
  };

  const handleRemoveImage = () => {
    setSelectedImage(null);
    setImageType("image");
    if (fileInputRef.current) {
      fileInputRef.current.value = "";
    }
  };

  const handleSend = async () => {
    if ((!input.trim() && !selectedImage) || isLoading) return;

    const currentMessage = input.trim();
    const currentConversationId = conversationId || localStorage.getItem(CONVERSATION_ID_KEY);

    const userMessage: ChatMessage = {
      id: Date.now().toString(),
      role: "user",
      content: selectedImage ? (currentMessage || "📷 [Image uploaded]") : currentMessage,
      timestamp: new Date(),
      searchType,
    };

    setMessages((prev) => [...prev, userMessage]);
    setInput("");
    setIsLoading(true);

    try {
      // Build request payload
      const requestPayload: any = {
        search_type: searchType,
      };
      
      if (currentMessage) {
        requestPayload.message = currentMessage;
      }
      
      if (selectedImage) {
        requestPayload.image = selectedImage;
        requestPayload.image_type = imageType;
      }
      
      if (currentConversationId) {
        requestPayload.conversation_id = currentConversationId;
      }
      
      const data = await sendChatMessage(requestPayload);
      
      // Clear image after sending
      setSelectedImage(null);
      setImageType("image");
      if (fileInputRef.current) {
        fileInputRef.current.value = "";
      }

      // Update conversation ID if returned
      if (data.conversation_id) {
        setConversationId(data.conversation_id);
      }

      const assistantMessage: ChatMessage = {
        id: (Date.now() + 1).toString(),
        role: "assistant",
        content: data.response,
        timestamp: new Date(),
        searchType: data.search_type as SearchType,
        sourceAttribution: data.source_attribution,
        aiExtractedMedicines: data.ai_extracted_medicines,
        confidence: data.confidence,
        medicines: data.medicines,
      };

      setMessages((prev) => [...prev, assistantMessage]);
      setCurrentSourceAttribution(data.source_attribution);
    } catch (error) {
      console.error("Error:", error);
      setMessages((prev) => [
        ...prev,
        {
          id: (Date.now() + 1).toString(),
          role: "assistant",
          content: "Sorry, I encountered an error. Please try again.",
          timestamp: new Date(),
        },
      ]);
    } finally {
      setIsLoading(false);
    }
  };

  const handleKeyPress = (e: React.KeyboardEvent) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      handleSend();
    }
  };

  const handleViewHistory = async () => {
    if (!conversationId) return;
    try {
      const data = await getConversation(conversationId);
      console.log("📚 Conversation History:", data);
      alert(`Conversation History:\n\nSession ID: ${data.conversation_id}\nMessages: ${data.message_count}\n\nCheck console for full details.`);
    } catch (error) {
      console.error("Error fetching conversation:", error);
      alert("Failed to fetch conversation history");
    }
  };

  return (
    <div className="flex h-screen bg-gray-50">
      {/* Main Chat Area */}
      <div className="flex-1 flex flex-col">
        {/* Header */}
        <div className="bg-white border-b border-gray-200 p-4 shadow-sm">
          <div className="max-w-4xl mx-auto">
            <div className="flex items-center justify-between mb-3">
              <div>
                <h1 className="text-2xl font-bold text-gray-800">Medical Chatbot</h1>
                {conversationId && (
                  <div className="mt-1">
                    <p className="text-xs text-gray-600 font-mono">
                      <span className="font-semibold">Session ID:</span> {conversationId.substring(0, 8)}...
                    </p>
                    <p className="text-xs text-gray-500">
                      {messages.length} message{messages.length !== 1 ? 's' : ''} in this conversation
                    </p>
                  </div>
                )}
              </div>
              <div className="flex items-center gap-3">
                <div className="flex items-center gap-2">
                  <label className="text-sm font-medium text-gray-700">
                    Search Type:
                  </label>
                  <select
                    value={searchType}
                    onChange={(e) => setSearchType(e.target.value as SearchType)}
                    className="px-3 py-2 border border-gray-300 rounded-lg bg-white text-gray-700 focus:outline-none focus:ring-2 focus:ring-blue-500 focus:border-transparent text-sm"
                    disabled={isLoading}
                  >
                    <option value="openai">OpenAI</option>
                    <option value="clinical">Clinical-BERT</option>
                    <option value="hybrid">Hybrid</option>
                  </select>
                  <span className="text-xs text-gray-500 bg-gray-100 px-2 py-1 rounded">
                    {searchType}
                  </span>
                </div>
                {conversationId && (
                  <button
                    onClick={handleViewHistory}
                    className="px-3 py-2 bg-gray-600 text-white rounded-lg text-sm hover:bg-gray-700 transition-colors"
                    title="View conversation history"
                  >
                    📚 History
                  </button>
                )}
                <button
                  onClick={() => setShowSourceAttribution(!showSourceAttribution)}
                  className="px-4 py-2 bg-blue-600 text-white rounded-lg hover:bg-blue-700 transition-colors flex items-center gap-2"
                >
                  <span>📋</span>
                  <span>View Sources</span>
                  {currentSourceAttribution.length > 0 && (
                    <span className="bg-blue-800 px-2 py-1 rounded-full text-xs">
                      {currentSourceAttribution.length}
                    </span>
                  )}
                </button>
              </div>
            </div>
          </div>
        </div>

        {/* Messages */}
        <div className="flex-1 overflow-y-auto p-4">
          <div className="max-w-4xl mx-auto space-y-4">
            {messages.length === 0 && (
              <div className="text-center text-gray-500 mt-20">
                <p className="text-lg">Welcome! Ask me about medicines.</p>
                <p className="text-sm mt-2">
                  Select a search type above and start chatting. You can also upload images or PDFs.
                </p>
              </div>
            )}

            {messages.map((message) => (
              <div
                key={message.id}
                className={`flex ${
                  message.role === "user" ? "justify-end" : "justify-start"
                }`}
              >
                <div
                  className={`max-w-3xl rounded-lg p-4 ${
                    message.role === "user"
                      ? "bg-blue-600 text-white"
                      : "bg-white border border-gray-200 shadow-md"
                  }`}
                >
                  <div className="flex items-center gap-2 mb-2">
                    <span className="text-xs font-semibold opacity-75">
                      {message.role === "user" ? "You" : "Assistant"}
                    </span>
                    {message.searchType && (
                      <span
                        className={`text-xs px-2 py-0.5 rounded ${
                          message.role === "user"
                            ? "bg-blue-700 text-white"
                            : "bg-gray-200 text-gray-700"
                        }`}
                      >
                        {message.searchType}
                      </span>
                    )}
                  </div>
                  <p className="whitespace-pre-wrap">{message.content}</p>
                  
                  {message.role === "user" && message.content.includes("[Image uploaded]") && (
                    <div className="mt-2 text-xs opacity-75 italic">
                      📷 Image was included in this message
                    </div>
                  )}
                  
                  {message.role === "assistant" && (
                    <>
                      {/* AI Extracted Medicines & Confidence */}
                      {(message.aiExtractedMedicines?.length || message.confidence !== undefined) && (
                        <div className="mt-3 pt-3 border-t border-gray-200">
                          <div className="flex items-center gap-3 text-sm flex-wrap">
                            {message.aiExtractedMedicines && message.aiExtractedMedicines.length > 0 && (
                              <div className="flex items-center gap-2">
                                <span className="text-gray-600 font-medium">AI Extracted:</span>
                                <span className="text-blue-600 font-semibold">
                                  {message.aiExtractedMedicines.join(", ")}
                                </span>
                              </div>
                            )}
                            {message.confidence !== undefined && (
                              <div className="flex items-center gap-2">
                                <span className="text-gray-600 font-medium">Confidence:</span>
                                <span className={`font-semibold ${
                                  message.confidence >= 0.8 ? "text-green-600" :
                                  message.confidence >= 0.6 ? "text-yellow-600" :
                                  "text-red-600"
                                }`}>
                                  {Math.round(message.confidence * 100)}%
                                </span>
                              </div>
                            )}
                          </div>
                        </div>
                      )}

                      {/* Source Attribution Button */}
                      {message.sourceAttribution && message.sourceAttribution.length > 0 && (
                        <div className="mt-3 pt-3 border-t border-gray-200">
                          <button
                            onClick={() => {
                              setCurrentSourceAttribution(message.sourceAttribution || []);
                              setShowSourceAttribution(true);
                            }}
                            className="text-sm text-blue-600 hover:text-blue-800 underline font-medium flex items-center gap-2"
                          >
                            <span>🔗 View database matches ({message.sourceAttribution.length})</span>
                            <span>→</span>
                          </button>
                          <p className="text-xs text-gray-500 mt-1">
                            Click to see how results match the database (grounding)
                          </p>
                        </div>
                      )}
                    </>
                  )}
                </div>
              </div>
            ))}

            {isLoading && (
              <div className="flex justify-start">
                <div className="bg-white border border-gray-200 rounded-lg p-4 shadow-md">
                  <div className="flex items-center gap-2">
                    <div className="animate-spin rounded-full h-4 w-4 border-b-2 border-blue-600"></div>
                    <span className="text-gray-600">Processing...</span>
                  </div>
                </div>
              </div>
            )}
          </div>
        </div>

        {/* Input Area */}
        <div className="bg-white border-t border-gray-200 p-4">
          <div className="max-w-4xl mx-auto">
            {/* Image Preview */}
            {selectedImage && (
              <div className="mb-3 p-3 bg-gray-50 rounded-lg border border-gray-200">
                <div className="flex items-center justify-between mb-2">
                  <span className="text-sm text-gray-600 font-medium">
                    📎 {imageType === "pdf" ? "PDF" : "Image"} selected
                  </span>
                  <button
                    onClick={handleRemoveImage}
                    className="text-red-600 hover:text-red-800 text-sm font-medium"
                  >
                    Remove
                  </button>
                </div>
                {imageType === "image" && (
                  <div className="mt-2">
                    <img
                      src={`data:image/jpeg;base64,${selectedImage}`}
                      alt="Preview"
                      className="max-h-32 rounded border border-gray-300"
                    />
                  </div>
                )}
              </div>
            )}
            
            <div className="flex gap-2">
              <input
                type="file"
                ref={fileInputRef}
                onChange={handleImageSelect}
                accept="image/*,.pdf"
                className="hidden"
                id="image-upload"
              />
              <label
                htmlFor="image-upload"
                className="px-4 py-3 bg-gray-100 text-gray-700 rounded-lg hover:bg-gray-200 cursor-pointer transition-colors flex items-center gap-2"
                title="Upload image or PDF"
              >
                📷
              </label>
              <input
                type="text"
                value={input}
                onChange={(e) => setInput(e.target.value)}
                onKeyPress={handleKeyPress}
                placeholder="Ask about medicines or upload a prescription..."
                className="flex-1 px-4 py-3 border border-gray-300 rounded-lg focus:outline-none focus:ring-2 focus:ring-blue-500 focus:border-transparent"
                disabled={isLoading}
              />
              <button
                onClick={handleSend}
                disabled={isLoading || (!input.trim() && !selectedImage)}
                className="px-6 py-3 bg-blue-600 text-white rounded-lg hover:bg-blue-700 disabled:bg-gray-400 disabled:cursor-not-allowed transition-colors"
              >
                Send
              </button>
            </div>
          </div>
        </div>
      </div>

      {/* Source Attribution Sidebar */}
      <SourceAttributionSidebar
        sourceAttribution={currentSourceAttribution}
        isOpen={showSourceAttribution}
        onClose={() => setShowSourceAttribution(false)}
      />
    </div>
  );
};
