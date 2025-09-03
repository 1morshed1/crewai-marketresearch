from typing import List
from crewai import Agent, Crew, Process, Task, LLM
from crewai.project import CrewBase, agent, crew, task

from crewai_tools import SerperDevTool, ScrapeWebsiteTool, DirectoryReadTool, FileWriterTool, FileReadTool
from pydantic import BaseModel, Field
from dotenv import load_dotenv
import os

# Load environment variables
_ = load_dotenv()

# Initialize LLM
llm = LLM(
    model="gemini/gemini-2.5-flash",
    temperature=0.7,
)

class Content(BaseModel):
    content_type: str = Field(...,
                              description="The type of content to be created (e.g., blog post, social media post, video)")
    topic: str = Field(..., description="The topic of the content")
    target_audience: str = Field(..., description="The target audience for the content")
    tags: List[str] = Field(..., description="Tags to be used for the content")
    content: str = Field(..., description="The content itself")

# Wrapper model for lists of Content
class ContentList(BaseModel):
    items: List[Content]

@CrewBase
class TheMarketingCrew():
    """The marketing crew is responsible for creating and executing marketing strategies, content creation, and managing marketing campaigns."""
    agents_config = 'config/agents.yaml'
    tasks_config = 'config/tasks.yaml'

    def __init__(self):
        super().__init__()
        # Ensure directories exist
        os.makedirs('resources/drafts', exist_ok=True)
        os.makedirs('resources/drafts/blogs', exist_ok=True)

    @agent
    def head_of_marketing(self) -> Agent:
        return Agent(
            config=self.agents_config['head_of_marketing'],
            tools=[
                SerperDevTool(),
                ScrapeWebsiteTool(),
                DirectoryReadTool(directory_path='resources/drafts'),
                FileWriterTool(),
                FileReadTool()
            ],
            verbose=True,
            llm=llm,
            allow_delegation=True,
            max_rpm=3
        )

    @agent
    def content_creator_social_media(self) -> Agent:
        return Agent(
            config=self.agents_config['content_creator_social_media'],
            tools=[
                SerperDevTool(),
                ScrapeWebsiteTool(),
                DirectoryReadTool(directory_path='resources/drafts'),
                FileWriterTool(),
                FileReadTool()
            ],
            verbose=True,
            llm=llm,
            allow_delegation=True,
            max_iter=30,
            max_rpm=3
        )

    @agent
    def content_writer_blogs(self) -> Agent:
        return Agent(
            config=self.agents_config['content_writer_blogs'],
            tools=[
                SerperDevTool(),
                ScrapeWebsiteTool(),
                DirectoryReadTool(directory_path='resources/drafts/blogs'),
                FileWriterTool(),
                FileReadTool()
            ],
            verbose=True,
            llm=llm,
            allow_delegation=True,
            max_iter=5,
            max_rpm=3
        )

    @agent
    def seo_specialist(self) -> Agent:
        return Agent(
            config=self.agents_config['seo_specialist'],
            tools=[
                SerperDevTool(),
                ScrapeWebsiteTool(),
                DirectoryReadTool(directory_path='resources/drafts'),
                FileWriterTool(),
                FileReadTool()
            ],
            verbose=True,
            llm=llm,
            allow_delegation=True,
            max_iter=3,
            max_rpm=3
        )

    @task
    def market_research(self) -> Task:
        return Task(
            config=self.tasks_config['market_research'],
            agent=self.head_of_marketing()
        )

    @task
    def prepare_marketing_strategy(self) -> Task:
        return Task(
            config=self.tasks_config['prepare_marketing_strategy'],
            agent=self.head_of_marketing(),
            context=[self.market_research()]
        )

    @task
    def create_content_calendar(self) -> Task:
        return Task(
            config=self.tasks_config['create_content_calendar'],
            agent=self.content_creator_social_media(),
            context=[self.prepare_marketing_strategy()]
        )

    @task
    def prepare_post_drafts(self) -> Task:
        return Task(
            config=self.tasks_config['prepare_post_drafts'],
            agent=self.content_creator_social_media(),
            output_pydantic=ContentList,
            context=[self.create_content_calendar()]
        )

    @task
    def prepare_scripts_for_reels(self) -> Task:
        return Task(
            config=self.tasks_config['prepare_scripts_for_reels'],
            agent=self.content_creator_social_media(),
            output_pydantic=ContentList,
            context=[self.create_content_calendar()]
        )

    @task
    def content_research_for_blogs(self) -> Task:
        return Task(
            config=self.tasks_config['content_research_for_blogs'],
            agent=self.content_writer_blogs(),
            context=[self.prepare_marketing_strategy()]
        )

    @task
    def draft_blogs(self) -> Task:
        return Task(
            config=self.tasks_config['draft_blogs'],
            agent=self.content_writer_blogs(),
            output_pydantic=ContentList,
            context=[self.content_research_for_blogs()]
        )

    @task
    def seo_optimization(self) -> Task:
        return Task(
            config=self.tasks_config['seo_optimization'],
            agent=self.seo_specialist(),
            output_pydantic=ContentList,
            context=[self.draft_blogs()]
        )

    @crew
    def marketingcrew(self) -> Crew:
        """Creates the Marketing crew"""
        return Crew(
            agents=self.agents,
            tasks=self.tasks,
            process=Process.sequential,
            verbose=True,
            planning=True,
            planning_llm=llm,
            max_rpm=3
        )


if __name__ == "__main__":
    from datetime import datetime

    inputs = {
        "product_name": "AI Powered Excel Automation Tool",
        "target_audience": "Small and Medium Enterprises (SMEs)",
        "product_description": "A tool that automates repetitive tasks in Excel using AI, saving time and reducing errors.",
        "budget": "BDT 50,000",
        "current_date": datetime.now().strftime("%Y-%m-%d"),
    }
    
    try:
        crew_instance = TheMarketingCrew()
        result = crew_instance.marketingcrew().kickoff(inputs=inputs)
        print("Marketing crew has been successfully created and run.")
        print(f"Result: {result}")
    except Exception as e:
        print(f"Error occurred: {e}")
        print("Please ensure your config files exist and environment variables are set properly.")