# Add these imports at the top of the file
import json
import os
import random
import logging
from datetime import datetime, timedelta

# Import the company templates
from local_company_templates import COMPANY_TEMPLATES

# Set up logging for this module
logger = logging.getLogger(__name__)

###
#  Add this function to generate rich mock data from a local file

### Local Data source for MVP testing

def load_local_startup_data():
    """Load startup data from local JSON file or generate if doesn't exist"""
    
    data_file = "docs/startup_data.json"
    
    if os.path.exists(data_file):
        with open(data_file, 'r') as f:
            return json.load(f)
    else:
        # Generate rich mock data and save it
        startup_data = generate_rich_startup_data()
        with open(data_file, 'w') as f:
            json.dump(startup_data, f, indent=2)
        return startup_data

###
# Add this function to generate rich mock data from a local file
###

def generate_rich_startup_data():
    """Generate realistic startup data for MVP testing"""
    
    logger.info("\n🏭 GENERATING RICH STARTUP DATA")
    logger.info("-" * 40)
    
    sectors_pool = ["Healthcare", "Fintech", "Cleantech", "AI/ML", "SaaS", "E-commerce", 
                   "Logistics", "EdTech", "Foodtech", "PropTech"]
    stages_pool = ["pre-seed", "seed", "series-a", "series-b"]
    locations_pool = ["UK", "Germany", "France", "Netherlands", "Spain", "Italy"]
    
    logger.info("📊 Data pools configured:")
    logger.info("  Sectors: %s", sectors_pool)
    logger.info("  Stages: %s", stages_pool)
    logger.info("  Locations: %s", locations_pool)
    
    companies = []
    
    # Use imported templates instead of defining them here
    company_templates = COMPANY_TEMPLATES
    
    logger.info("\n🏢 Generating %d companies from templates...", len(company_templates))
    
    for i, template in enumerate(company_templates):
        logger.info("\n🔨 GENERATING COMPANY %d: %s", i+1, template["name"])
        
        company_id = f"startup-{i+1:03d}"
        
        # Generate random but realistic data
        ticket_min = random.choice([50000, 100000, 250000, 500000])
        ticket_max = ticket_min * random.randint(2, 10)
        location = random.choice(locations_pool)
        
        logger.info("  💰 Ticket range: £%s - £%s", f"{ticket_min:,}", f"{ticket_max:,}")
        logger.info("  📍 Location: %s", location)
        logger.info("  🏷️ Sectors: %s", template["sectors"])
        logger.info("  📈 Stage: %s", template["stage"])
        
        # Generate scraped docs
        base_date = datetime.now() - timedelta(days=random.randint(7, 90))
        logger.info("  📅 Base date: %s (%d days ago)", base_date.strftime("%Y-%m-%d"), (datetime.now() - base_date).days)
        
        company = {
            "company_id": company_id,
            "name": template["name"],
            "tagline": template["tagline"],
            "website": f"https://{template['name'].lower().replace(' ', '')}.com",
            "sectors": template["sectors"],
            "stage": template["stage"],
            "ticket_min": ticket_min,
            "ticket_max": ticket_max, 
            "location": location,
            "scraped_docs": [
                {
                    "doc_id": f"{company_id}-news",
                    "type": "press_release",
                    "url": f"https://techcrunch.com/{template['name'].lower().replace(' ', '-')}-funding",
                    "date": base_date.strftime("%Y-%m-%d"),
                    "text": template["news"]
                },
                {
                    "doc_id": f"{company_id}-traction",
                    "type": "company_update", 
                    "url": f"https://{template['name'].lower().replace(' ', '')}.com/blog/growth-update",
                    "date": (base_date + timedelta(days=15)).strftime("%Y-%m-%d"),
                    "text": template["traction"]
                },
                {
                    "doc_id": f"{company_id}-hiring",
                    "type": "jobs",
                    "url": f"https://linkedin.com/company/{template['name'].lower().replace(' ', '-')}/jobs",
                    "date": (base_date + timedelta(days=30)).strftime("%Y-%m-%d"),
                    "text": f"We're hiring! Looking for senior engineers, sales, and operations roles. Join us as we scale {template['tagline'].lower()}."
                }
            ]
        }
        
        # Log generated documents
        logger.info("  📄 Generated %d documents:", len(company["scraped_docs"]))
        for j, doc in enumerate(company["scraped_docs"], 1):
            logger.info("    %d. %s (%s) - %s", j, doc["type"], doc["date"], doc["text"][:50] + "...")
        
        companies.append(company)
        logger.info("  ✅ Company %s generated successfully", template["name"])
        
    logger.info("\n🎉 GENERATION COMPLETED: %d companies created", len(companies))
    logger.info("=" * 40)
    return companies

# Update your config to use local data
LOCAL_DATA_CONFIG = {
    "name": "Local Startup Database (MVP)",
    "listing_url": "local://startup_data.json",
    "selectors": {
        "entry": "company",
        "title": "name",
        "link": "website", 
        "summary": "tagline",
        "date": "scraped_docs[0].date",
        "amount": "ticket_max"
    }
}

# Use local data config
CURRENT_CONFIG = LOCAL_DATA_CONFIG