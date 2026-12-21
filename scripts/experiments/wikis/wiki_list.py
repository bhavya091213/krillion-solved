"""Topic wikis to crawl, chosen from franchise / show / game / band names in dev prompt TEXTS
(see prompt_names.py output; answers were not used). (source name, api.php URL, prompt cue)."""

FANDOM = [
    ("starwars", "Star Wars"), ("marvelcinematicuniverse", "Marvel Cinematic Universe / MCU"),
    ("marvel", "Avengers, superpower"), ("dc", "Justice League, Superman"), ("batman", "Batman villain"),
    ("lotr", "Lord of the Rings"), ("harrypotter", "Harry Potter"), ("disney", "Disney villain / princess"),
    ("pixar", "Pixar, Toy Story"), ("dreamworks", "DreamWorks Animation"), ("nintendo", "Nintendo franchise"),
    ("ghibli", "Studio Ghibli"), ("jamesbond", "James Bond"), ("scoobydoo", "Scooby-Doo"),
    ("simpsons", "Simpsons"), ("shrek", "Shrek"), ("memory-alpha", "Star Trek"),
    ("looneytunes", "Looney Tunes"), ("friends", "Friends"), ("theoffice", "The Office"),
    ("gameofthrones", "Game of Thrones"), ("muppet", "Sesame Street, Muppet"),
    ("transformers", "Transformers"), ("seinfeld", "Seinfeld"), ("breakingbad", "Breaking Bad"),
    ("wiisports", "Wii Sports"), ("monopoly", "Monopoly"), ("seuss", "Dr. Seuss"),
    ("roalddahl", "Roald Dahl"), ("stephenking", "Stephen King"), ("snl", "Saturday Night Live"),
    ("taylorswift", "Taylor Swift"), ("cartoonnetwork", "Cartoon Network"),
    ("disneychannel", "Disney Channel"), ("netflix", "Netflix original series"),
    ("mythology", "mythology, Norse / Greek gods"), ("mario", "Mario character"),
    ("pokemon", "Pokemon (fandom copy)"),
]

WIKIS = [(name, f"https://{name}.fandom.com/api.php", cue) for name, cue in FANDOM] + [
    ("bulbapedia", "https://bulbapedia.bulbagarden.net/w/api.php", "Pokemon"),
    ("minecraft_wiki", "https://minecraft.wiki/api.php", "Minecraft"),
    ("mariowiki", "https://www.mariowiki.com/api.php", "Mario"),
]
