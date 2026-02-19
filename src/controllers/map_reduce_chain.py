
from langchain.chains import MapReduceDocumentsChain, LLMChain
from langchain.chains.combine_documents.stuff import StuffDocumentsChain
from .map_prompt import map_prompt
from .reduce_prompt import reduce_prompt
from langchain_community.llms import HuggingFacePipeline
from transformers import pipeline, AutoTokenizer, AutoModelForSeq2SeqLM


model_id = "MBZUAI/LaMini-Flan-T5-248M"
tokenizer = AutoTokenizer.from_pretrained(model_id)
model = AutoModelForSeq2SeqLM.from_pretrained(model_id)

summarizer_pipe = pipeline(
    "summarization",
    model=model,
    tokenizer=tokenizer,
    device=-1,
    model_kwargs={"max_length": 512, "min_length": 30}
)

llm = HuggingFacePipeline(pipeline=summarizer_pipe)

def build_map_reduce_chain():
    # MAP
    map_chain = LLMChain(
        llm=llm,
        prompt=map_prompt
    )

    # REDUCE
    reduce_chain = LLMChain(
        llm=llm,
        prompt=reduce_prompt
    )

    combine_documents_chain = StuffDocumentsChain(
        llm_chain=reduce_chain,
        document_variable_name="text"
    )

    map_reduce_chain = MapReduceDocumentsChain(
        llm_chain=map_chain,
        combine_documents_chain=combine_documents_chain,
        document_variable_name="text",
        return_intermediate_steps=False
    )

    return map_reduce_chain