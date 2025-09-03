# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

This is a LiveKit Agents Voice AI Assistant - a Python application that creates real-time conversational AI agents with speech-to-text (Deepgram), LLM reasoning (OpenAI), and text-to-speech (Cartesia) capabilities.

## Development Commands

### Package Management
- `uv sync` - Install dependencies from lock file
- `uv add <package>` - Add new dependency
- `uv remove <package>` - Remove dependency

### Running the Agent
- `uv run src/agent.py download-files` - Pre-download ML models (run once after setup)
- `uv run src/agent.py console` - Interactive terminal conversation for testing
- `uv run src/agent.py dev` - Development mode for frontend integration
- `uv run src/agent.py start` - Production mode

### Task Commands (via taskfile.yaml)
- `task install` - Bootstrap application (same as `uv sync`)
- `task dev` - Run in development mode
- `task post_create` - Show post-template setup instructions

### Testing and Quality
- `uv run pytest` - Run comprehensive test suite with LLM-based evaluations
- `ruff check` - Lint code
- `ruff format` - Format code

## Environment Setup

Required API keys in `.env.local`:
- `LIVEKIT_URL`, `LIVEKIT_API_KEY`, `LIVEKIT_API_SECRET` - LiveKit server credentials
- `OPENAI_API_KEY` - OpenAI API access
- `DEEPGRAM_API_KEY` - Speech-to-text service
- `CARTESIA_API_KEY` - Text-to-speech service

Setup: Copy `.env.example` to `.env.local` and configure keys.

## Code Architecture

### Core Agent Pattern
The main `Assistant` class in `src/agent.py` extends LiveKit's `Agent` base class and implements:
- **Voice Pipeline**: STT → LLM → TTS processing chain
- **Function Tools**: Methods decorated with `@ai_callable` are automatically exposed to the LLM
- **Event-Driven**: Callbacks for interruptions, metrics, and agent lifecycle
- **Async Throughout**: Full async/await pattern for real-time processing

### Key Components
- **Agent Session**: Dependency injection container for STT, TTS, LLM services  
- **Plugin Architecture**: Swappable providers (currently Deepgram, OpenAI, Cartesia)
- **Metrics Collection**: Built-in usage tracking and performance monitoring
- **Function Calling**: Weather lookup example shows how to add external API capabilities

### Testing Framework
Uses LiveKit's evaluation system with LLM-based judging for:
- Conversational quality (friendliness, helpfulness)
- Function calling accuracy
- Error handling and safety
- Information grounding

## Production Configuration

- **Enhanced Noise Cancellation**: Enabled for telephony/web applications
- **Preemptive Responses**: Lower latency through response prediction  
- **Docker**: Multi-stage builds with non-root execution
- **Model Pre-loading**: ML models downloaded at build time for faster startup