"""
Multimodal AI Agent - Main entry point.

This agent can process various file types (PDF, CSV, etc.) and respond to user queries about their contents.
"""

import os
from pathlib import Path
from typing import List, Optional

import langwatch
from openinference.instrumentation.agno import AgnoInstrumentor

from agno.agent import Agent
from agno.media import File
from agno.models.openai import OpenAIChat

# Load environment variables
from dotenv import load_dotenv
load_dotenv()

# Initialize LangWatch instrumentation
langwatch.setup(instrumentors=[AgnoInstrumentor()])

def create_agent():
    """Create and configure the multimodal agent."""
    # Get the prompt from LangWatch
    prompt = langwatch.prompts.get("multimodal_agent")

    # Create the agent with OpenAI GPT-4o (supports multimodal inputs)
    agent = Agent(
        model=OpenAIChat(id="gpt-4o"),
        instructions=prompt.prompt,
        markdown=True,
    )

    return agent

def process_files(file_paths: List[str]) -> List[File]:
    """Convert file paths to Agno File objects."""
    files = []
    for path in file_paths:
        if path.startswith(('http://', 'https://')):
            # URL
            files.append(File(url=path))
        else:
            # Local file
            filepath = Path(path)
            if filepath.exists():
                files.append(File(filepath=filepath))
            else:
                print(f"Warning: File {path} does not exist")
    return files

def main():
    """Main function to run the agent interactively."""
    print("🤖 Multimodal AI Agent")
    print("======================")
    print("This agent can analyze PDF, CSV, and other file types.")
    print("Usage: python app/main.py [file1.pdf] [file2.csv] ...")
    print("Then enter your query about the files.")
    print()

    # Get file paths from command line arguments
    import sys
    file_paths = sys.argv[1:] if len(sys.argv) > 1 else []

    # Create agent
    agent = create_agent()

    # Process files
    files = process_files(file_paths)

    if files:
        print(f"📁 Loaded {len(files)} file(s):")
        for file in files:
            if hasattr(file, 'url') and file.url:
                print(f"  - {file.url}")
            elif hasattr(file, 'filepath') and file.filepath:
                print(f"  - {file.filepath}")
        print()

    # Interactive loop
    while True:
        try:
            user_input = input("💬 Your query (or 'quit' to exit): ").strip()
            if user_input.lower() in ['quit', 'exit', 'q']:
                break

            if not user_input:
                continue

            print("\n🤔 Processing...")
            print("-" * 50)

            # Run the agent
            if files:
                response = agent.run(user_input, files=files)
            else:
                response = agent.run(user_input)

            print(response.content)
            print("-" * 50)
            print()

        except KeyboardInterrupt:
            print("\n👋 Goodbye!")
            break
        except Exception as e:
            print(f"❌ Error: {e}")
            print()

if __name__ == "__main__":
    main()
