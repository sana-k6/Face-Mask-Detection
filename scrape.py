from icrawler.builtin import BingImageCrawler

# Define where to save images
crawler = BingImageCrawler(storage={'root_dir': 'face_masks'})

# Start the crawl
crawler.crawl(
    keyword='person with a face mask', 
    max_num=200,
    min_size=(400, 400) # Only download high-quality images
)