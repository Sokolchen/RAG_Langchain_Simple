import bs4
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_classic.chains.history_aware_retriever import create_history_aware_retriever
from langchain_classic.chains.retrieval import create_retrieval_chain
from langchain_community.document_loaders import WebBaseLoader
from langchain_community.vectorstores import Chroma
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables import RunnableWithMessageHistory
from langchain_openai import OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from MyLLM import deepseek_llm
from langchain_community.chat_message_histories import ChatMessageHistory

#设定目标网站，定义需要爬取的对象
loader = WebBaseLoader(web_paths=["https://lilianweng.github.io/posts/2023-06-23-agent"],
                       bs_kwargs=dict(
                           parse_only=bs4.SoupStrainer(class_=("post-header","post-title","post-content","articleTitle","content","article__box","article__title"))
                       )
)
docs = loader.load()
#保存爬取数据
# print(len(docs))
# print(docs)
#设定文本切割器参数（此博客较大，提高切割大小与可重复文本的数量）
splitter = RecursiveCharacterTextSplitter(chunk_size=1000,chunk_overlap=200)

split_data = splitter.split_documents(docs)
#存储为向量，此处使用OPENAI的Embedding功能
vectorstore = Chroma.from_documents(documents=split_data,embedding=OpenAIEmbeddings())

#检索器
retriever = vectorstore.as_retriever()

#整合 定义系统提示（context为langchain自行注入）
#此处以一篇英文博客来作示例，为方便理解采用中文输入/输出，作如下提示词设置
system_prompt = """你是一个能处理问答任务的智能助手，用户会使用中文来对你进行对应文本的提问，
你必须遵守以下工作流程：
使用以下的检索文档来回答问题。如果你不知道问题的答案,直接说你不知道。
如果访问的网站为非中文，先将用户的需求转换成对应的文字再去检索文档中寻找答案，
把检索的答案转换回中文后才可以回答用户的问题。
如果知道，回答时最多使用三个句子，保证答案简洁。\n

{context}
"""
#对话的prompt模板，此段为RAG的核心机制，设定了一个“system，history，user”的模板
prompt = ChatPromptTemplate.from_messages(
    [
        ("system",system_prompt),
        MessagesPlaceholder("chat_history"),#插入历史对话
        ("human","{input}")
    ]
)

#得到chain1（无法做检索，用于生成回答：知识库+prompt+LLM->回答）
#create_stuff_documents_chain意味着把所有文档“写进”prompt
chain_1=create_stuff_documents_chain(deepseek_llm,prompt)

#得到有检索器的chain2（下为初步检验的代码，已被注释）
# chain_2=create_retrieval_chain(retriever,chain_1)
#
# resp = chain_2.invoke({
#     "input":"什么是任务的拆解？",
#     "chat_history": []
# })
# print(resp["answer"])

#再添加子链，它采用最新用户输入问题与聊天记录，相当于构建一个新的历史感知检索器
#重要：这是一个新的独立任务，是用于改写问题的
#eg：任务1：用户问题->回答 任务2:用户问题+历史记录->改写后问题
#第2个任务中使用了contextualize_q_system_prompt
contextualize_q_system_prompt = """给定一段聊天历史以及最新的用户问题
（该问题可能会引用聊天历史中的上下文），
请将其整理成一个无需依赖聊天历史即可被理解的独立问题。
不要回答该问题，仅在需要时对其进行改写，否则直接返回原问题即可。
"""

retriever_history_temp = ChatPromptTemplate.from_messages(
    [
        ("system",contextualize_q_system_prompt),
        MessagesPlaceholder("chat_history"),
        ("human","{input}")
    ]
)
#帮助检索器理解上下文

#新子链，处理历史对话
history_chain = create_history_aware_retriever(
    deepseek_llm,
    retriever,
    retriever_history_temp
)

#保存问答历史记录,以每个会话id为键，以会话的历史对象为value
#sessionid的意义是区分不同用户对话
store = {}

def get_session_history(session_id:str):
    if session_id not in store:
        store[session_id] = ChatMessageHistory()
    return store[session_id]

#创建一个父chain（组合上面注释的chain1，实现整个rag功能）
main_chain = create_retrieval_chain(history_chain,chain_1)


result_chain = RunnableWithMessageHistory(
    main_chain,
    get_session_history,
    input_messages_key="input",
    history_messages_key="chat_history",
    output_messages_key="answer"
)
"""
 其内部可以理解为：
 result_chain.invoke(
     {"input":"什么是任务拆解？"},
     config={"configurable":{"session_id":"sokol"}}
 )

1.读取历史：history = get_session_history("sokol")

2.执行main_chain：
main_chain.invoke({
    "input": input,
    "chat_history": history
})

3.保存对话，user+aimessage
"""

#第一轮对话测试
resp1=result_chain.invoke(
    {"input":"这是一篇什么文章"},
    config={"configurable":{"session_id":"sokol"}}
)
print(resp1["answer"])

#第二轮对话测试
resp2=result_chain.invoke(
    {"input":"其中的知识拆解是怎么做到的"},
    config={"configurable":{"session_id":"sokol"}}
)
print(resp2["answer"])
