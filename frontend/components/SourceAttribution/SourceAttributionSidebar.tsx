"use client";

import React from "react";
import { SourceMatch } from "@/types";

interface SourceAttributionSidebarProps {
  sourceAttribution: SourceMatch[];
  isOpen: boolean;
  onClose: () => void;
}

export const SourceAttributionSidebar: React.FC<SourceAttributionSidebarProps> = ({
  sourceAttribution,
  isOpen,
  onClose,
}) => {
  if (!isOpen) return null;

  const getMatchBadgeColor = (matchType: string) => {
    switch (matchType) {
      case "exact":
        return "bg-green-100 text-green-800 border-green-300";
      case "generic":
      case "brand":
        return "bg-blue-100 text-blue-800 border-blue-300";
      case "semantic":
        return "bg-purple-100 text-purple-800 border-purple-300";
      case "keyword":
        return "bg-cyan-100 text-cyan-800 border-cyan-300";
      case "partial":
      case "generic_partial":
        return "bg-yellow-100 text-yellow-800 border-yellow-300";
      case "fuzzy":
        return "bg-orange-100 text-orange-800 border-orange-300";
      case "no_match":
        return "bg-red-100 text-red-800 border-red-300";
      default:
        return "bg-gray-100 text-gray-800 border-gray-300";
    }
  };

  const getMatchLabel = (matchType: string) => {
    switch (matchType) {
      case "exact":
        return "Exact Match";
      case "generic":
        return "Generic Match";
      case "brand":
        return "Brand Match";
      case "semantic":
        return "Semantic Match";
      case "keyword":
        return "Keyword Match";
      case "partial":
        return "Partial Match";
      case "generic_partial":
        return "Generic Partial";
      case "fuzzy":
        return "Fuzzy Match";
      case "no_match":
        return "Not Found";
      default:
        return matchType;
    }
  };

  return (
    <div className="fixed right-0 top-0 h-full w-96 bg-white shadow-xl z-50 overflow-y-auto border-l border-gray-300">
      <div className="sticky top-0 bg-gradient-to-r from-blue-50 to-white border-b border-gray-200 p-4 flex justify-between items-center shadow-sm">
        <div>
          <h2 className="text-xl font-semibold text-gray-800">
            🔗 Source Attribution (Grounding)
          </h2>
          <p className="text-xs text-gray-600 mt-1">
            How results match the database
          </p>
        </div>
        <button
          onClick={onClose}
          className="text-gray-500 hover:text-gray-700 text-2xl font-bold"
          title="Close sidebar"
        >
          ×
        </button>
      </div>

      <div className="p-4 space-y-4">
        {sourceAttribution.length === 0 ? (
          <div className="text-center py-8">
            <p className="text-gray-500 mb-2">No source attribution available</p>
            <p className="text-xs text-gray-400">
              This means no database matches were found for the query
            </p>
          </div>
        ) : (
          <>
            <div className="mb-4 p-3 bg-blue-50 rounded-lg border border-blue-200">
              <p className="text-sm font-semibold text-blue-900 mb-1">
                📊 Grounding Summary
              </p>
              <p className="text-xs text-blue-700">
                Showing how {sourceAttribution.length} result{sourceAttribution.length !== 1 ? 's' : ''} match the database
              </p>
            </div>
            {sourceAttribution.map((match, index) => (
            <div
              key={index}
              className="border border-gray-200 rounded-lg p-4 hover:shadow-md transition-shadow"
            >
              {/* Query Term / Match Info */}
              <div className="mb-3">
                <div className="flex items-center gap-2 mb-2">
                  <span className="text-sm font-medium text-gray-600">
                    Query:
                  </span>
                  <span className="text-sm font-semibold text-blue-600">
                    {match.query_term}
                  </span>
                </div>
                <div className="flex items-center gap-2 flex-wrap">
                  <span
                    className={`px-2 py-1 rounded text-xs font-medium border ${getMatchBadgeColor(
                      match.match_type
                    )}`}
                  >
                    {getMatchLabel(match.match_type)}
                  </span>
                  <span className="text-xs text-gray-500">
                    {Math.round(match.match_confidence * 100)}% confidence
                  </span>
                  {match.similarity_score !== undefined && (
                    <span className="text-xs text-purple-600">
                      Similarity: {Math.round(match.similarity_score * 100)}%
                    </span>
                  )}
                </div>
                {match.match_reason && (
                  <div className="mt-2 text-xs text-gray-600 bg-gray-50 rounded p-2">
                    <span className="font-medium">Match Reason:</span>{" "}
                    {match.match_reason}
                  </div>
                )}
              </div>

              {/* Database Match */}
              {match.database_match ? (
                <div className="border-t border-gray-200 pt-3">
                  <div className="flex items-center gap-2 mb-2">
                    <span className="text-sm font-medium text-gray-600">
                      Database Entry:
                    </span>
                  </div>
                  <div className="bg-gray-50 rounded p-3 space-y-2">
                    <div>
                      <span className="text-xs text-gray-500">Name:</span>
                      <p className="text-sm font-semibold text-gray-800">
                        {match.database_match.name}
                      </p>
                    </div>
                    {match.database_match.generic_name && (
                      <div>
                        <span className="text-xs text-gray-500">
                          Generic Name:
                        </span>
                        <p className="text-sm text-gray-700">
                          {match.database_match.generic_name}
                        </p>
                      </div>
                    )}
                    {match.database_match.brand_name && (
                      <div>
                        <span className="text-xs text-gray-500">Brand:</span>
                        <p className="text-sm text-gray-700">
                          {match.database_match.brand_name}
                        </p>
                      </div>
                    )}
                    {match.database_match.dosage && (
                      <div>
                        <span className="text-xs text-gray-500">Dosage:</span>
                        <p className="text-sm text-gray-700">
                          {match.database_match.dosage}
                        </p>
                      </div>
                    )}
                    {match.database_match.form && (
                      <div>
                        <span className="text-xs text-gray-500">Form:</span>
                        <p className="text-sm text-gray-700">
                          {match.database_match.form}
                        </p>
                      </div>
                    )}
                    {match.database_match.indications && (
                      <div>
                        <span className="text-xs text-gray-500">
                          Indications:
                        </span>
                        <p className="text-sm text-gray-700">
                          {match.database_match.indications}
                        </p>
                      </div>
                    )}
                  </div>
                </div>
              ) : (
                <div className="border-t border-gray-200 pt-3">
                  <p className="text-sm text-red-600 font-medium">
                    ⚠️ No matching database entry found
                  </p>
                  <p className="text-xs text-gray-500 mt-1">
                    This medicine was extracted by AI but not found in the
                    database.
                  </p>
                </div>
              )}

              {/* Match Visualization */}
              <div className="mt-3 pt-3 border-t border-gray-200">
                <div className="flex items-center gap-2">
                  <div className="flex-1 bg-gray-200 rounded-full h-2">
                    <div
                      className="bg-blue-500 h-2 rounded-full transition-all"
                      style={{
                        width: `${match.match_confidence * 100}%`,
                      }}
                    ></div>
                  </div>
                  <span className="text-xs text-gray-500">
                    Match Score: {Math.round(match.match_confidence * 100)}%
                  </span>
                </div>
              </div>
            </div>
          ))}
          </>
        )}
      </div>

      {/* Summary */}
      <div className="sticky bottom-0 bg-gray-50 border-t border-gray-200 p-4">
        <div className="text-sm">
          <div className="flex justify-between mb-2">
            <span className="text-gray-600">Total Results:</span>
            <span className="font-semibold">
              {sourceAttribution.length}
            </span>
          </div>
          <div className="flex justify-between mb-2">
            <span className="text-gray-600">Database Matches:</span>
            <span className="font-semibold text-green-600">
              {
                sourceAttribution.filter((m) => m.database_match !== null)
                  .length
              }
            </span>
          </div>
          <div className="flex justify-between mb-2">
            <span className="text-gray-600">High Confidence (≥80%):</span>
            <span className="font-semibold text-green-600">
              {
                sourceAttribution.filter(
                  (m) => m.match_confidence >= 0.8 && m.database_match !== null
                ).length
              }
            </span>
          </div>
          <div className="flex justify-between">
            <span className="text-gray-600">Not Found:</span>
            <span className="font-semibold text-red-600">
              {
                sourceAttribution.filter((m) => m.database_match === null)
                  .length
              }
            </span>
          </div>
        </div>
      </div>
    </div>
  );
};

