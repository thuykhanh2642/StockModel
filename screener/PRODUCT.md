# Product

<!-- impeccable:product-schema 1 -->

## Platform

web

## Stack

The user selected a portable local application with a browser dashboard. Streamlit replaces the original React/FastAPI frontend proposal. Python services remain independent of the UI. Windows and macOS receive separate bundles.

## Users

Initially the owner, doing personal morning stock research. Recipients may use their own Claude/OpenAI API credentials or a local Ollama model.

## Product Purpose

Discover premarket movers and investigate source-backed potential catalysts. Preserve the distinction between a documented event and its inferred relationship to a price move.

## Capabilities and Constraints

Configurable universe, 5% minimum gap, 20 candidates, five-minute price freshness, 24-hour news lookback. yfinance for initial market data and news, Firecrawl for search and scraping, Ollama initially, interchangeable model providers, SQLite history. Show coverage, timestamps, stale data, and incomplete research. Never disguise simulated data as live data. No trading or brokerage integration.

## Current Delivery

The screener is now part of StockModel. Its Movers page (`movers.py` and `web/` in the main folder) uses this code and is the main way in. The Streamlit app here still runs on its own, and in Docker on a NAS.

Available: scans of about 5,900 stocks, news from Yahoo Finance and Firecrawl, write-ups by a local Ollama model, the morning market warning, a watchlist, and scheduled scans in Docker. Not available: write-ups by Claude or OpenAI models, and scheduled scans on the desktop. Do not present those as available features.

## Product Principles

- Source evidence and data quality are visible.
- Local execution and user-owned credentials remain available.
- Portable bundles require no separate Python installation.
- Missing evidence and retrieval failures are distinguishable.
