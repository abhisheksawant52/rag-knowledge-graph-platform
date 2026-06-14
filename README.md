# 🕸️ RAG Knowledge Graph Platform

![Neo4j](https://img.shields.io/badge/Neo4j-KnowledgeGraph-green)
![RAG](https://img.shields.io/badge/RAG-GraphEnhanced-blue)
![Kubernetes](https://img.shields.io/badge/Kubernetes-Ready-orange)

## Overview
Enterprise Retrieval-Augmented Generation platform enhanced with Knowledge Graphs and entity relationships.

## Features
- Knowledge Graph Retrieval
- Entity Extraction
- Relationship Discovery
- Neo4j Integration
- Graph Traversal
- Kubernetes Deployment
- CI/CD Automation

## Architecture

User -> FastAPI
          -> Entity Extraction
          -> Knowledge Graph (Neo4j)
          -> Graph Retrieval
          -> LLM

## Quick Start

docker build -t rag-knowledge-graph-platform .
docker run -p 8000:8000 rag-knowledge-graph-platform
