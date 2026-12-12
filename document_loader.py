
from io import BytesIO

from pypdf import PdfReader
from docx import Document as WordDocument
from langchain_core.documents import Document


def load_documents(uploaded_files):

    documents = []

    for file in uploaded_files:

        file_name = file.name
        file_type = file_name.lower().split(".")[-1]
        file_bytes = file.getvalue()

        # PDF document processing
        if file_type == "pdf":

            reader = PdfReader(BytesIO(file_bytes))

            for page_number, page in enumerate(
                reader.pages, start=1
            ):

                text = page.extract_text() or ""

                if text.strip():

                    documents.append(
                        Document(
                            page_content=text,
                            metadata={
                                "source": file_name,
                                "page": page_number
                            }
                        )
                    )

        # Word document processing
        elif file_type == "docx":

            word_doc = WordDocument(
                BytesIO(file_bytes)
            )

            paragraphs = [
                paragraph.text
                for paragraph in word_doc.paragraphs
                if paragraph.text.strip()
            ]

            # Extract content from Word tables
            for table in word_doc.tables:

                for row in table.rows:

                    row_text = " | ".join(
                        cell.text for cell in row.cells
                    )

                    paragraphs.append(row_text)

            text = "\n".join(paragraphs)

            if text.strip():

                documents.append(
                    Document(
                        page_content=text,
                        metadata={
                            "source": file_name
                        }
                    )
                )

        # Text document processing
        elif file_type == "txt":

            text = file_bytes.decode(
                "utf-8",
                errors="replace"
            )

            if text.strip():

                documents.append(
                    Document(
                        page_content=text,
                        metadata={
                            "source": file_name
                        }
                    )
                )

    return documents
