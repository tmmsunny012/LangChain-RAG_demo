"""
LangChain + OpenAI + Pinecone Integration Demo
A simple RAG (Retrieval Augmented Generation) application
"""

import os
from dotenv import load_dotenv
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_pinecone import PineconeVectorStore
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.chains import RetrievalQA
from langchain.schema import Document
from pinecone import Pinecone, ServerlessSpec

# Load environment variables
load_dotenv()

class RAGApplication:
    def __init__(self):
        """Initialize the RAG application with OpenAI and Pinecone"""
        self.openai_api_key = os.getenv("OPENAI_API_KEY")
        self.pinecone_api_key = os.getenv("PINECONE_API_KEY")
        self.pinecone_environment = os.getenv("PINECONE_ENVIRONMENT")
        self.index_name = os.getenv("PINECONE_INDEX_NAME", "langchain-demo")

        # Validate environment variables
        if not all([self.openai_api_key, self.pinecone_api_key]):
            raise ValueError("Missing required environment variables")

        # Initialize embeddings
        self.embeddings = OpenAIEmbeddings(
            openai_api_key=self.openai_api_key
        )

        # Initialize Pinecone
        self.pc = Pinecone(api_key=self.pinecone_api_key)
        self.setup_pinecone_index()

        # Initialize LLM
        self.llm = ChatOpenAI(
            temperature=0.7,
            model="gpt-3.5-turbo",
            openai_api_key=self.openai_api_key
        )

        self.vectorstore = None
        self.qa_chain = None

    def setup_pinecone_index(self):
        """Create Pinecone index if it doesn't exist"""
        try:
            # Check if index exists
            existing_indexes = [index.name for index in self.pc.list_indexes()]

            if self.index_name not in existing_indexes:
                print(f"Creating new Pinecone index: {self.index_name}")
                self.pc.create_index(
                    name=self.index_name,
                    dimension=1536,  # OpenAI embedding dimension
                    metric="cosine",
                    spec=ServerlessSpec(
                        cloud="aws",
                        region="us-east-1"
                    )
                )
                print(f"Index '{self.index_name}' created successfully")
            else:
                print(f"Using existing index: {self.index_name}")
        except Exception as e:
            print(f"Error setting up Pinecone index: {e}")
            raise

    def ingest_documents(self, texts):
        """
        Ingest documents into Pinecone vector store

        Args:
            texts: List of text strings to ingest
        """
        print(f"\nIngesting {len(texts)} documents...")

        # Create Document objects
        documents = [Document(page_content=text) for text in texts]

        # Split documents into chunks
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200,
            length_function=len
        )
        split_docs = text_splitter.split_documents(documents)

        print(f"Split into {len(split_docs)} chunks")

        # Create vector store and add documents
        self.vectorstore = PineconeVectorStore.from_documents(
            documents=split_docs,
            embedding=self.embeddings,
            index_name=self.index_name
        )

        print("Documents ingested successfully!")

    def setup_qa_chain(self):
        """Setup the Question-Answering chain"""
        if self.vectorstore is None:
            # If no documents ingested, connect to existing index
            self.vectorstore = PineconeVectorStore(
                index_name=self.index_name,
                embedding=self.embeddings
            )

        # Create retrieval QA chain
        self.qa_chain = RetrievalQA.from_chain_type(
            llm=self.llm,
            chain_type="stuff",
            retriever=self.vectorstore.as_retriever(
                search_kwargs={"k": 3}  # Retrieve top 3 relevant chunks
            ),
            return_source_documents=True
        )

        print("QA chain setup complete!")

    def query(self, question):
        """
        Query the RAG system

        Args:
            question: The question to ask

        Returns:
            dict: Response containing answer and source documents
        """
        if self.qa_chain is None:
            self.setup_qa_chain()

        print(f"\nQuestion: {question}")
        result = self.qa_chain.invoke({"query": question})

        print(f"\nAnswer: {result['result']}")
        print(f"\nSources used: {len(result['source_documents'])} documents")

        return result


def main():
    """Main function to demonstrate the RAG application"""
    print("=" * 60)
    print("LangChain + OpenAI + Pinecone RAG Demo")
    print("=" * 60)

    # Initialize the application
    app = RAGApplication()

    # Sample documents about artificial intelligence
    sample_documents = [
        """
        Artificial Intelligence (AI) is the simulation of human intelligence processes
        by machines, especially computer systems. These processes include learning,
        reasoning, and self-correction. AI applications include expert systems,
        natural language processing, speech recognition and machine vision.
        """,
        """
        Machine Learning is a subset of AI that provides systems the ability to
        automatically learn and improve from experience without being explicitly
        programmed. Machine learning focuses on the development of computer programs
        that can access data and use it to learn for themselves.
        """,
        """
        Deep Learning is a subset of machine learning that uses neural networks with
        multiple layers. These deep neural networks attempt to simulate the behavior
        of the human brain, allowing it to learn from large amounts of data. Deep
        learning drives many AI applications like self-driving cars, voice assistants,
        and image recognition.
        """,
        """
        Natural Language Processing (NLP) is a branch of AI that helps computers
        understand, interpret and manipulate human language. NLP draws from many
        disciplines, including computer science and computational linguistics, to
        bridge the gap between human communication and computer understanding.
        """,
        """
        Computer Vision is a field of AI that trains computers to interpret and
        understand the visual world. Using digital images from cameras and videos
        and deep learning models, machines can accurately identify and classify
        objects and then react to what they see.
        """
    ]

    # Ingest sample documents
    app.ingest_documents(sample_documents)

    # Setup QA chain
    app.setup_qa_chain()

    # Example queries
    questions = [
        "What is Artificial Intelligence?",
        "What is the difference between Machine Learning and Deep Learning?",
        "What applications use AI?"
    ]

    for question in questions:
        print("\n" + "=" * 60)
        app.query(question)

    print("\n" + "=" * 60)
    print("Demo completed!")
    print("=" * 60)


if __name__ == "__main__":
    main()
