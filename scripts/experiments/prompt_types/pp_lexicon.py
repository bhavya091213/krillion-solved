"""Hand-written word lists for prompt_parser.py (no models, no embeddings)."""

from __future__ import annotations

NUMBER_WORDS = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8,
                "nine": 9, "ten": 10, "eleven": 11, "twelve": 12, "single": 1, "double": 2}
NUM = r"(?:\d+(?:[.,]\d+)*|" + "|".join(NUMBER_WORDS) + r")"

# nouns that name a work / product / member of a franchise ("a Roald Dahl book", "a Seinfeld character")
WORK_NOUNS = (r"songs?|singles?|albums?|tracks?|movies?|films?|books?|novels?|characters?|villains?|heroes?|"
              r"games?|episodes?|shows?|series|skins?|types?|features?|products?|applications?|apps?|models?|"
              r"flavou?rs?|varieties|variety|items?|weapons?|spells?|locations?|places?|cars?|vehicles?|"
              r"members?|toys?|sandwich(?:es)?|drinks?|sauces?|cereals?|levels?|maps?|cards?|moves?|"
              r"abilit(?:y|ies)|planets?|worlds?|creatures?|monsters?|consoles?|controllers?|accessor(?:y|ies)|"
              r"brands?|lines?|sets?|figures?|ships?|play|plays|operas?|musicals?|poems?|paintings?|"
              r"sculptures?|companions?|quotes?|catchphrases?|stores?|restaurants?|menu items?|dish(?:es)?|"
              r"courses?|programs?|services?|channels?|titles?|editions?|versions?|releases?|tours?|devices?|franchises?|"
              r"exclusives?|villains?|teams?|weapons?")

# capitalised words that are not franchise names when they start the head phrase
NOT_FRANCHISE = {"English", "Spanish", "French", "German", "Italian", "Japanese", "Chinese", "Korean", "Greek",
                 "Roman", "Norse", "Egyptian", "American", "British", "Irish", "Scottish", "Welsh", "Indian",
                 "Mexican", "Canadian", "Australian", "African", "Asian", "European", "Russian", "Brazilian",
                 "Dutch", "Swiss", "Thai", "Turkish", "Arabic", "Hindu", "Jewish", "Christian", "Muslim",
                 "Biblical", "Latin", "Olympic", "Christmas", "Halloween", "Easter", "Thanksgiving", "US", "UK",
                 "U.S.", "Caribbean", "Scandinavian", "Nordic", "Polish", "Portuguese", "Vietnamese", "Filipino",
                 "Hawaiian", "Middle", "Southern", "Northern", "Western", "Eastern", "Central", "South", "North",
                 "East", "West", "New", "Native", "Persian", "Ottoman", "Viking", "Celtic", "Aztec", "Mayan",
                 "Inca", "Sanskrit", "Hebrew", "Yiddish", "Swedish", "Norwegian", "Danish", "Finnish", "Ukrainian",
                 "Peruvian", "Argentine", "Colombian", "Cuban", "Jamaican", "Moroccan", "Ethiopian", "Lebanese",
                 "Israeli", "Iranian", "Pakistani", "Bangladeshi", "Indonesian", "Malaysian", "Singaporean",
                 "Hungarian", "Czech", "Austrian", "Belgian", "Icelandic", "Tex-Mex", "Cajun", "Southeast",
                 "Victorian", "Medieval", "Renaissance", "Baroque", "Gothic", "Roman-era", "Wild",
                 "Real", "Famous", "Classic", "Modern", "Ancient", "Popular", "Major", "Current", "Former",
                 "Common", "National", "World", "Winter", "Summer", "Grand", "Great", "Pacific", "Atlantic",
                 "Arctic", "Antarctic", "Mediterranean", "Latin-American", "Kosher", "Halal", "Vegan",
                 "K-pop", "J-pop", "TV", "Netflix-original", "Anime", "Broadway", "Shakespearean", "Disney-like", "Sci-Fi", "Netflix-like"}

# capitalised adjectives / place words that mark an origin or place ("a Mexican dish", "an African country")
DEMONYM_SUFFIX = r"(?:an|ese|ish|ic|i|ch|ian|ean)"
PLACE_HEAD_SKIP = {"dictionary", "pronunciation", "spelling", "god", "goddess", "gods", "deity", "emperor", "emperors", "pharaoh", "word", "words",
                   "letter", "phrase", "name", "names", "numeral", "numerals", "alphabet", "myth", "mythology",
                   "hero", "creature", "monster", "philosopher"}

LEAGUES = r"NBA|NFL|MLB|NHL|MLS|WNBA|UFC|WWE|WWF|F1|Formula 1|Formula One|NASCAR|PGA|ATP|WTA|Premier League|" \
          r"La Liga|Serie A|Bundesliga|Champions League|IPL|NCAA|K-pop|K-Pop"
BLOCS = r"European Union|EU|NATO|United Nations|UN|G7|G8|G20|Commonwealth|OPEC|BRICS|ASEAN|African Union|" \
        r"Schengen|eurozone|Eurozone|British Empire|Soviet Union|USSR|Ivy League|Big Ten|SEC|Big 12|ACC|" \
        r"Pac-12|Rock and Roll Hall of Fame|Hall of Fame|Fortune 500|S&P 500|Avengers|Justice League|" \
        r"X-Men|Beatles|Rolling Stones|Kardashian|royal family|Royal Family|Rat Pack|Founding Fathers"
AWARDS = r"Oscars?|Academy Awards?|Grammys?|Grammy Awards?|Emmys?|Tonys?|Tony Awards?|Golden Globes?|Nobel|" \
         r"Pulitzer|Ballon d.Or|Heisman|Cy Young|MVP|Hall of Fame|Olympic (?:gold|silver|bronze|medal)s?|" \
         r"gold medals?|medals?|Super Bowls?|World Series|Stanley Cup|NBA (?:title|championship|Finals)|" \
         r"World Cup|Wimbledon|Grand Slam|grand slam|Michelin stars?|Booker|Hugo|Newbery|Caldecott|" \
         r"Eurovision|BAFTA|Palme d.Or|Player of the (?:Season|Year)|Rookie of the Year|" \
         r"(?:world )?champion(?:ship)?s?|titles?|EGOT|Platinum|platinum|Diamond|knighted|"\
         r"Time Person of the Year|Man of the Match"
EVENTS = r"Olympics|Olympic Games|World Cup|Super Bowl|Eurovision|Met Gala|Coachella|Woodstock|Live Aid|" \
         r"halftime show|Wrestlemania|WrestleMania|Expo|World's Fair|Tour de France|Grand Prix|Wimbledon|" \
         r"Oscars ceremony|Olympic torch"
STATUS = r"current(?:ly)?|former|living|alive|extinct|retired|active|deceased|dead|defunct|discontinued|" \
         r"historic(?:al)?|present-day|modern-day|still (?:in production|running|airing|sold|made|active)|" \
         r"no longer|reigning|sitting|serving|ongoing|upcoming|released"
COLOURS = r"red|orange|yellow|golden|gold|green|blue|purple|violet|pink|white|black|brown|grey|gray|silver|" \
          r"clear|colou?rless|transparent|striped|spotted|rainbow|multicolou?red|beige|turquoise|teal"
COMPARE = r"(?:bigger|larger|smaller|taller|shorter|heavier|lighter|faster|slower|longer|older|younger|" \
          r"hotter|colder|deeper|higher|lower|cheaper|wider|stronger|louder)\s+than"
ABILITY = r"(?:can(?:not|'t)?|could|is able to|are able to|able to)\s+\w+|\bthat (?:lives?|lays?|eats?|" \
          r"hibernates?|migrates?|swims?|flies|glows?|produces?|grows?|has|have|uses?|contains?|comes? in|" \
          r"is made|are made|was made|were made|is used|are used|were used|was used|requires?|needs?|" \
          r"floats?|melts?|burns?|changes?|sheds?|hunts?|spins?|rolls?|stings?|bites?|runs?|moves?|makes?|" \
          r"plays?|holds?|turns?|opens?|beeps?|rings?|is|are|isn't|aren't|was|were|had|took|takes?|goes|go|" \
          r"went|became|appear(?:s|ed)?|features?|uses?|bears?|borders?|includes?)\b"
OPINION = r"overrated|underrated|scary|scariest|creepy|cute|cutest|ugly|annoying|boring|beautiful|" \
          r"best|worst|favou?rite|greatest|iconic|disgusting|gross|delicious|tasty|cool|coolest|funny|" \
          r"funniest|weird|weirdest|strange|romantic|relaxing|stressful|dangerous|terrifying|adorable|" \
          r"overpriced|underappreciated|embarrassing|satisfying|guilty pleasure|unpopular|most hated|" \
          r"classic|legendary|cringe|cringy|nostalgic|elegant|fancy|luxurious|healthy|unhealthy|smelly|" \
          r"sad|saddest|happy|happiest|memorable|controversial|dumb|stupid|silly|evil|good|bad|nice|" \
          r"famous|well-known|popular|notable|common|iconic|beloved|hated|polarizing|lucky|unlucky"
OPINION_STRONG = r"overrated|underrated|scary|scariest|creepy|cute|cutest|ugly|annoying|boring|beautiful|" \
                 r"best(?! (?:Picture|Actor|Actress|Director|New|Animated|Original|Supporting|Song|Album|Film|" \
                 r"Feature|Rap|Pop|Rock|Country|Comedy|Drama|Musical|Score|Player|Male|Female))|worst|favou?rite|greatest|disgusting|gross|delicious|tasty|cool|coolest|funny|" \
                 r"funniest|weird|weirdest|romantic|relaxing|stressful|terrifying|adorable|overpriced|" \
                 r"underappreciated|embarrassing|satisfying|guilty pleasure|unpopular|most hated|cringe|" \
                 r"cringy|nostalgic|smelly|saddest|happiest|memorable|controversial|dumb|stupid|silly|" \
                 r"polarizing|lucky|unlucky|evil|dangerous|fancy|healthy|unhealthy"
POPULAR = r"famous|well-known|popular|notable|most common|most popular|best-selling|bestselling|" \
          r"highest-grossing|top-selling|most streamed|most-streamed|most viewed|most-viewed|most widely|" \
          r"most spoken|most-spoken|largest|biggest|most populous|tallest|longest|oldest|richest|" \
          r"most followed|most-followed|top[- ]\d+|\d[\d,]* most"
ASSOC = r"\bsomething\b|\bsomeone\b|\byou'?d?\b|\byour\b|\bpeople\b|\bfound (?:in|on|at)\b|" \
        r"\bkept (?:in|on)\b|\btypically\b|\bcommonly\b|\busually\b|\boften\b|\bassociated with\b|" \
        r"\brelated to\b|\bsold (?:in an?|as an?|at an?)\b|\bat an? \w+|\bon an? \w+|\bin an? \w+ (?:kit|room|kitchen|" \
        r"bathroom|office|car|bag|drawer|garage|garden|backyard)|\bwhere people\b|\bused (?:to|for|in|at|on|by)\b"
LEXICAL = r"\bword\b|\bwords\b|\bsynonyms?\b|\bantonyms?\b|\bmeans?\b|\bmeaning\b|\bslang\b|\bidioms?\b|" \
          r"\bphrases?\b|\bborrowed from\b|\babbreviations?\b|\bacronyms?\b|\binterjections?\b|" \
          r"\bexclamations?\b|\bverbs?\b|\badjectives?\b|\bnouns?\b|\bprefix(?:es)?\b|\bsuffix(?:es)?\b|" \
          r"\btongue twisters?\b|\bonomatopoeia\b|\bportmanteau\b|\bterms? of endearment\b|\bsayings?\b|" \
          r"\bnicknames?\b|\bcompound words?\b|\bpalindromes?\b|\bhomophones?\b|\bplural\b|\bcontractions?\b"
