"""Events that must be there, by their English Wikipedia article, and firsts of science, travel and culture that Wikidata has no event for.
One per line:  Article | t=title to show ; d=date ; p=article of the place ; k=kind ; w=more search words
Without d and p the date and place come from Wikidata. Every d is checked against the text of the article by then-build.py, which prints what it cannot find.
Dates: 1853-04-16, 1928, -261, 1632/1653. A year with ~ in front is about right only."""
import re
SOUTH_ASIA = """
Mohenjo-daro | t=Mohenjo-daro is built ; d=~-2500 ; k=founding ; w=indus valley civilisation harappa
Harappa | d=~-2600 ; k=founding ; t=Harappa grows into a city ; w=indus valley civilisation
Battle of the Hydaspes | w=alexander porus jhelum
Kalinga War | w=ashoka odisha
Sanchi | t=The Great Stupa of Sanchi ; d=~-250 ; k=building ; w=ashoka
Ajanta Caves | k=building
Ellora Caves | d=~600 ; k=building
Nalanda mahavihara | t=Nalanda is founded ; d=~427 ; k=founding ; w=university monastery
Muhammad ibn al-Qasim | t=Arab conquest of Sindh ; d=711 ; p=Banbhore ; k=war ; w=sindh
Sack of Somnath
First Battle of Tarain
Second Battle of Tarain
Siege of Chittorgarh (1303)
Siege of Chittorgarh (1535)
Siege of Chittorgarh (1567–1568)
Timur | t=Timur sacks Delhi ; d=1398-12 ; p=Delhi ; k=siege ; w=tamerlane sultanate
First Battle of Panipat
Second Battle of Panipat
Third Battle of Panipat
Battle of Khanwa
Battle of Chausa
Battle of Ghaghra
Battle of Kannauj | d=1540-05-17 ; p=Kannauj ; k=battle ; w=humayun sher shah
Battle of Haldighati
Battle of Talikota
Battle of Saraighat
Battle of Pratapgad
Battle of Pavan Khind
Battle of Sinhagad
Treaty of Purandar (1665)
Battle of Surat
Battle of Karnal
Battle of Plassey
Battle of Buxar
Battle of Wandiwash
Battle of Colachel
Black Hole of Calcutta
Great Bengal famine of 1770
Chalisa famine | d=1783/1784 ; p=Delhi ; k=famine
Doji bara famine | d=1791/1792 ; p=Hyderabad ; k=famine
Siege of Seringapatam (1799)
First Anglo-Mysore War
Second Anglo-Mysore War
Third Anglo-Mysore War
Fourth Anglo-Mysore War
First Anglo-Maratha War
Second Anglo-Maratha War
Third Anglo-Maratha War
Battle of Assaye
Battle of Koregaon
Vellore Mutiny
First Anglo-Sikh War
Second Anglo-Sikh War
Indian Rebellion of 1857 | w=sepoy mutiny 1857 first war of independence
Siege of Cawnpore
Siege of Lucknow
Siege of Delhi
Siege of Jhansi
Battle of Saragarhi
Orissa famine of 1866
Great Famine of 1876–1878
1897 Assam earthquake
1950 Assam–Tibet earthquake
1934 Nepal–India earthquake
Partition of Bengal (1905) | t=Partition of Bengal ; d=1905-10-16 ; p=Kolkata ; k=politics ; w=curzon
Delhi Durbar | t=Delhi Durbar of 1911 ; d=1911-12-12 ; p=Coronation Park, Delhi ; k=politics
Champaran Satyagraha
Kheda Satyagraha of 1918
Jallianwala Bagh massacre | w=amritsar
Non-cooperation movement (1919–1922) | t=Non-cooperation movement ; d=1920/1922 ; p=New Delhi ; k=protest ; w=gandhi freedom
Chauri Chaura incident
Kakori conspiracy | d=1925-08-09 ; p=Kakori ; k=event ; w=train robbery freedom bismil ashfaqulla azad
Chittagong armoury raid
Salt March | w=dandi gandhi
Bardoli Satyagraha | d=1928 ; p=Bardoli ; k=protest ; w=patel
Quit India Movement | p=Gowalia Tank
Bengal famine of 1943
Royal Indian Navy mutiny
Direct Action Day | w=great calcutta killings
Noakhali riots
Partition of India | p=New Delhi
Indian independence movement | p=New Delhi ; w=freedom struggle gandhi
Indian Independence Act 1947 | d=1947-07-18 ; p=London ; k=politics
Tryst with Destiny | t=India becomes independent ; d=1947-08-15 ; p=New Delhi ; k=independence ; w=independence day freedom nehru tryst with destiny
Assassination of Mahatma Gandhi | p=Gandhi Smriti
Annexation of Hyderabad | w=operation polo
Annexation of Junagadh | d=1947-11-09 ; p=Junagadh ; k=politics
Annexation of Goa | w=operation vijay
Constitution of India | t=India becomes a republic ; d=1950-01-26 ; p=New Delhi ; k=politics ; w=republic day constitution
1951–52 Indian general election | p=New Delhi
Indo-Pakistani war of 1947–1948
Indo-Pakistani war of 1965
Indo-Pakistani war of 1971
Kargil War | w=operation vijay tiger hill
Battle of Tololing
Battle of Tiger Hill
2025 India–Pakistan conflict | w=operation sindoor
2025 Pahalgam attack
Battle of Longewala
Battle of Asal Uttar
Battle of Chawinda
Battle of Dograi
Battle of Basantar
Operation Trident (1971)
Tashkent Declaration
Shimla Agreement
Sino-Indian War
Nathu La and Cho La clashes
Battle of Rezang La
2020–2021 China–India skirmishes | w=galwan
2016 Uri attack
2016 Indian Line of Control strike | w=uri surgical strike
2019 Pulwama attack
2019 Balakot airstrike
Siachen conflict
Operation Meghdoot
2001–2002 India–Pakistan standoff
Naxalbari uprising
Chipko movement | d=1973 ; p=Chamoli district ; k=protest
Green Revolution in India
Smiling Buddha | w=pokhran nuclear
Pokhran-II | w=nuclear 1998
The Emergency (India) | p=New Delhi
Operation Blue Star | w=golden temple
Assassination of Indira Gandhi
1984 anti-Sikh riots
Bhopal disaster | w=gas tragedy union carbide
Air India Flight 182 | w=kanishka
Assassination of Rajiv Gandhi
Economic liberalisation in India | p=New Delhi ; k=politics
Demolition of the Babri Masjid | w=ayodhya
Bombay riots
1993 Bombay bombings | w=mumbai blasts
Purulia arms drop case
Charkhi Dadri mid-air collision
1999 Odisha cyclone
Indian Airlines Flight 814 | w=ic 814 kandahar
1993 Latur earthquake
2001 Gujarat earthquake | w=bhuj
2001 Indian Parliament attack
2002 Gujarat violence | w=godhra riots
Akshardham Temple attack
2004 Indian Ocean earthquake and tsunami
Maharashtra floods of 2005 | w=mumbai floods 26 july ; t=Mumbai floods of 2005 ; p=Mumbai
2006 Mumbai train bombings
2007 Samjhauta Express bombings
2008 Mumbai attacks | w=26/11 taj hotel cst
2008 Jaipur bombings
2010 Commonwealth Games
2011 Indian anti-corruption movement | w=anna hazare
2012 Delhi gang rape and murder | w=nirbhaya
2012 India blackouts
2013 North India floods | w=kedarnath uttarakhand
2014 Kashmir floods
2015 South Indian floods | w=chennai floods
2016 Indian banknote demonetisation | p=New Delhi ; w=note ban modi
2018 Kerala floods
Cyclone Fani
Cyclone Amphan
Cyclone Tauktae
Revocation of the special status of Jammu and Kashmir | t=Article 370 is revoked ; d=2019-08-05 ; p=Srinagar ; k=politics ; w=article 370 kashmir special status
Citizenship Amendment Act protests
2020 Delhi riots
2020–2021 Indian farmers' protest
Visakhapatnam gas leak
2021 Uttarakhand flood
2022 Morbi bridge collapse
2023 Odisha train collision | w=balasore coromandel express
2023–2025 Manipur violence
Uttarakhand tunnel rescue
2023 G20 New Delhi summit
Ram Mandir | t=Ram Mandir opens in Ayodhya ; d=2024-01-22 ; k=building ; w=ram temple pran pratishtha
2024 Wayanad landslides
2013 Prayag Kumbh Mela | t=Kumbh Mela of 2013 ; d=2013-01-14 ; p=Triveni Sangam ; k=festival ; w=prayagraj allahabad
2019 Prayag Ardh Kumbh Mela
2025 Prayag Maha Kumbh Mela | w=mahakumbh prayagraj allahabad
2025 Prayag Maha Kumbh Mela crowd crush
1954 Prayag Kumbh Mela stampede
Air India Flight 171 | w=ahmedabad crash
2025 Bengaluru crowd crush
2025 Delhi car explosion
Air India Flight 101
Air India Express Flight 812
Air India Express Flight 1344
1995 Firozabad rail collision
Gaisal train collision
Gyaneshwari Express train derailment
1983 Cricket World Cup | w=kapil dev
1983 Cricket World Cup final | w=kapil dev lords
2011 Cricket World Cup final | w=dhoni wankhede
2011 Cricket World Cup
1996 Cricket World Cup final
2007 World Twenty20 final
2007 World Twenty20
2023 Cricket World Cup final
2024 Men's T20 World Cup final
1987 Cricket World Cup final
2025 Women's Cricket World Cup final
1951 Asian Games
1982 Asian Games
Rail transport in India | t=India's first passenger train, Bombay to Thane ; d=1853-04-16 ; p=Chhatrapati Shivaji Terminus ; k=science ; w=mumbai railway first train
Chandrayaan-1
Chandrayaan-2
Chandrayaan-3 | w=vikram moon
Mars Orbiter Mission | w=mangalyaan
Aryabhata (satellite)
Rohini Satellite 1 | d=1980-07-18 ; p=Satish Dhawan Space Centre ; k=spaceflight ; w=isro slv first indian satellite
Aditya-L1
PSLV-C37
Raja Harishchandra | t=Raja Harishchandra, India's first feature film ; d=1913 ; p=Mumbai ; k=culture ; w=bollywood cinema phalke
Vasco da Gama | t=Vasco da Gama reaches Calicut ; d=1498-05-20 ; p=Kozhikode ; k=expedition ; w=india sea route
Discovery of the sea route to India
Portuguese conquest of Goa
Battle of Diu (1509)
Siege of Diu (1538)
Raman scattering | t=Discovery of the Raman effect ; d=1928-02-28 ; p=Kolkata ; k=science ; w=cv raman
Great Trigonometrical Survey
Taj Mahal
Qutb Minar | d=~1199 ; k=building ; w=qutub minar
Red Fort
Gateway of India
Chhatrapati Shivaji Terminus | d=1888 ; k=building ; w=victoria terminus cst vt csmt mumbai
Brihadisvara Temple, Thanjavur
Konark Sun Temple
Fatehpur Sikri
Harmandir Sahib | w=golden temple
Lotus Temple
Statue of Unity
Mumbai Trans Harbour Link | d=2024-01-12 ; k=building ; w=atal setu
Bandra–Worli Sea Link
Bhakra Dam | d=1963-10-22 ; k=building
Sardar Sarovar Dam | d=2017-09-17 ; k=building
Navi Mumbai International Airport | t=Navi Mumbai International Airport opens ; d=2025-10-08 ; k=building
Sri Lankan Civil War
Black July
Battle of Mullaitivu (1996)
Assassination of Ranasinghe Premadasa
Indian intervention in the Sri Lankan Civil War | w=ipkf
2019 Sri Lanka Easter bombings
2022 Sri Lankan protests | w=aragalaya
1987–1989 JVP insurrection
Nepalese Civil War
Nepalese royal massacre
April 2015 Nepal earthquake
2025 Nepalese Gen Z protests
2025 Nepalese Gen Z protests
Anglo-Nepalese War
1953 British Mount Everest expedition | t=First climb of Mount Everest ; w=hillary tenzing summit ; p=Mount Everest
1996 Mount Everest disaster
2014 Mount Everest ice avalanche
1970 Bhola cyclone
Bengali language movement | w=language martyrs day ekushey
Operation Searchlight
Bangladesh Liberation War
Bangladesh genocide
Assassination of Sheikh Mujibur Rahman
1991 Bangladesh cyclone
Rana Plaza collapse
July Revolution (Bangladesh) | w=sheikh hasina
Lahore Resolution | d=1940-03 ; p=Lahore ; k=politics ; w=pakistan muslim league
Assassination of Liaquat Ali Khan
Assassination of Benazir Bhutto
2005 Kashmir earthquake
2010 Pakistan floods
2022 Pakistan floods
2014 Peshawar school massacre
Killing of Osama bin Laden | w=abbottabad operation neptune spear
2008 Islamabad Marriott Hotel bombing
1935 Quetta earthquake
Chagai-I
1992 Cricket World Cup final
First Anglo-Burmese War
Third Anglo-Burmese War
8888 Uprising
Cyclone Nargis
2021 Myanmar coup d'état
2025 Myanmar earthquake
Rohingya genocide
Rohingya conflict
First Anglo-Afghan War
Second Anglo-Afghan War
Third Anglo-Afghan War
1842 retreat from Kabul | d=1842-01 ; p=Gandamak ; k=battle ; w=elphinstone british afghan
Soviet–Afghan War
2001 fall of Kabul
Fall of Kabul (2021)
Battle of Tora Bora
Buddhas of Bamiyan | t=Destruction of the Buddhas of Bamiyan ; d=2001-03 ; k=event
2023 Herat earthquakes
2025 Kunar earthquake
1959 Tibetan uprising
British expedition to Tibet
1988 Maldives coup attempt | w=operation cactus
Sikkim expedition
"""
ASIA = """
Battle of Zhuolu
Battle of Muye
Battle of Changping
Qin's wars of unification
Terracotta Army | t=The Terracotta Army is buried ; d=~-210 ; k=building ; w=xi'an qin emperor warriors
Great Wall of China | d=~-220 ; k=building
Battle of Gaixia
Battle of Red Cliffs
Yellow Turban Rebellion
Battle of Fei River
Grand Canal (China) | d=~609 ; k=building ; p=Hangzhou
Battle of Talas
An Lushan rebellion
Battle of Yamen
Siege of Baghdad
Siege of Xiangyang | w=mongol
Mongol invasions of Japan
Mongol invasions and conquests
Battle of Ain Jalut
Battle of Kalka River
Mongol conquest of the Khwarazmian Empire
Siege of Samarkand (1220)
Battle of Lake Poyang
Ming treasure voyages | w=zheng he ; p=Nanjing
Forbidden City | d=1406/1420 ; k=building
1556 Shaanxi earthquake
Battle of Shanhai Pass
Yangzhou massacre
First Opium War
Second Opium War
Treaty of Nanking
Taiping Rebellion | w=nanjing hong xiuquan
Boxer Rebellion | w=beijing
First Sino-Japanese War
Second Sino-Japanese War
Nanjing Massacre | w=rape of nanking
Marco Polo Bridge incident
Mukden incident
Long March
1911 Revolution
Wuchang Uprising
May Fourth Movement
Proclamation of the People's Republic of China
Chinese Civil War
Huaihai campaign
Great Leap Forward | p=Beijing
Great Chinese Famine
Cultural Revolution | p=Beijing
1976 Tangshan earthquake
1989 Tiananmen Square protests and massacre
2008 Sichuan earthquake
2008 Summer Olympics
2008 Summer Olympics opening ceremony
1931 China floods
1938 Yellow River flood
1975 Banqiao Dam failure
Three Gorges Dam
Handover of Hong Kong
2014 Hong Kong protests
2019–2020 Hong Kong protests
February 28 incident
1999 Jiji earthquake
Taipei 101 | d=2004-12-31 ; k=building
Shenzhou 5
Chang'e 4
Chang'e 5
Expo 2010
Sino-Vietnamese War
Sino-Soviet border conflict
Battle of Sekigahara
Battle of Okehazama
Battle of Nagashino
Honnō-ji incident
Siege of Osaka
Genpei War
Battle of Dan-no-ura
Ōnin War
Shimabara Rebellion
Perry Expedition
Meiji Restoration
Boshin War
Battle of Hakodate
Satsuma Rebellion
Russo-Japanese War
Battle of Tsushima
Siege of Port Arthur
Battle of Mukden
1923 Great Kantō earthquake
Attack on Pearl Harbor
Battle of Midway
Battle of Iwo Jima
Battle of Okinawa
Bombing of Tokyo
Atomic bombings of Hiroshima and Nagasaki
Atomic bombings of Hiroshima and Nagasaki | t=Atomic bombing of Hiroshima ; d=1945-08-06 ; p=Hiroshima ; k=attack ; w=nuclear bomb little boy enola gay world war 2
Atomic bombings of Hiroshima and Nagasaki | t=Atomic bombing of Nagasaki ; d=1945-08-09 ; p=Nagasaki ; k=attack ; w=nuclear bomb fat man bockscar world war 2
Surrender of Japan
1964 Summer Olympics
Expo '70
Great Hanshin earthquake
Tokyo subway sarin attack
2011 Tōhoku earthquake and tsunami
Fukushima nuclear accident
2024 Noto earthquake
Assassination of Shinzo Abe
Japan Air Lines Flight 123
Shinkansen | t=The first Shinkansen line opens ; d=1964-10-01 ; p=Tokyo Station ; k=science ; w=bullet train japan
Tokyo Skytree
Imjin War
Battle of Myeongnyang
Battle of Hansan Island
Donghak Peasant Revolution
March First Movement
Korean War
Battle of Inchon
Battle of Chosin Reservoir
Pusan Perimeter
Korean Armistice Agreement
Gwangju Uprising
1988 Summer Olympics
2002 FIFA World Cup
Sinking of MV Sewol
Seoul Halloween crowd crush
2024 South Korean martial law crisis
Korean Air Lines Flight 007
2006 North Korean nuclear test
2018 North Korea–United States Singapore Summit
2018 Winter Olympics
Battle of Bạch Đằng (938)
Battle of Bạch Đằng (1288)
Battle of Ngọc Hồi-Đống Đa
Battle of Dien Bien Phu
Vietnam War
Tet Offensive
Mỹ Lai massacre
Fall of Saigon
Gulf of Tonkin incident
Battle of Khe Sanh
Battle of Huế
Operation Rolling Thunder
Trưng sisters' rebellion | d=40/43 ; p=Hanoi ; k=rebellion
Proclamation of Independence of the Democratic Republic of Vietnam | t=Vietnam declares independence ; d=1945-09-02 ; p=Hanoi ; k=independence ; w=ho chi minh
Angkor Wat | d=~1150 ; k=building
Cambodian genocide
Fall of Phnom Penh
Cambodian Civil War
Tham Luang cave rescue
Burmese–Siamese War (1765–1767)
1997 Asian financial crisis | p=Bangkok
1973 Thai popular uprising
2025 Cambodia–Thailand conflict
Death Railway | t=The Burma Railway is built ; d=1942/1943 ; p=Kanchanaburi ; k=event ; w=burma railway kwai world war 2
1815 eruption of Mount Tambora
1883 eruption of Krakatoa
Borobudur
Java War
Indonesian National Revolution
Proclamation of Indonesian Independence
Indonesian mass killings of 1965–66
Bandung Conference
2002 Bali bombings
2006 Yogyakarta earthquake
2018 Sulawesi earthquake and tsunami
2018 Lombok earthquake
Indonesian invasion of East Timor
Fall of Singapore
Malayan Emergency
Malayan campaign
Proclamation of Singapore | t=Singapore leaves Malaysia ; d=1965-08-09 ; p=Singapore ; k=independence
Capture of Malacca (1511)
Petronas Towers
Malaysia Airlines Flight 370
Malayan Declaration of Independence | t=Malaya becomes independent ; d=1957-08-31 ; p=Kuala Lumpur ; k=independence ; w=malaysia merdeka
Battle of Mactan
Philippine–American War
Philippine Revolution
Battle of Manila (1945)
Battle of Leyte Gulf
Bataan Death March
People Power Revolution
Assassination of Ninoy Aquino
1991 eruption of Mount Pinatubo
Typhoon Haiyan
Battle of Marawi
MV Doña Paz
Battle of Manila Bay
"""
MIDDLE = """
Uruk | t=Uruk grows into a city ; d=~-4000 ; k=founding
Battle of Megiddo (15th century BC)
Battle of Kadesh
Great Pyramid of Giza | d=~-2600 ; k=building ; w=khufu cheops pyramids egypt
Fall of Babylon
Fall of Nineveh
Siege of Lachish
Siege of Jerusalem (587 BC)
Battle of Opis
Battle of Gaugamela
Battle of Issus
Siege of Tyre (332 BC)
Battle of the Granicus
Battle of Carrhae
Siege of Jerusalem (70 CE)
Siege of Masada
Bar Kokhba revolt
Crucifixion of Jesus
Battle of Badr
Battle of Uhud
Battle of the Trench
Conquest of Mecca
Hijrah
Battle of the Yarmuk
Battle of al-Qadisiyyah
Battle of Nahavand
Battle of Karbala
Battle of Siffin
Round city of Baghdad
Battle of Manzikert
Siege of Jerusalem (1099)
Battle of Hattin
Siege of Jerusalem (1187)
Siege of Acre (1189–1191)
Fall of Acre
Siege of Antioch
Siege of Baghdad (1258)
Sack of Aleppo (1400)
Battle of Ankara
Fall of Constantinople
Battle of Chaldiran
Battle of Marj Dabiq
Battle of Ridaniya
Siege of Rhodes (1522)
Battle of Mosul (2016–2017)
Siege of Kut
Gallipoli campaign
Battle of Megiddo (1918)
Arab Revolt
Armenian genocide
Sykes–Picot Agreement
Balfour Declaration
Turkish War of Independence
Greco-Turkish War (1919–1922)
Burning of Smyrna
Treaty of Lausanne
Proclamation of the Republic of Turkey
1948 Arab–Israeli War
Israeli Declaration of Independence
Nakba
Deir Yassin massacre
King David Hotel bombing
Suez Crisis
Six-Day War
Yom Kippur War
1953 Iranian coup d'état
Iranian Revolution
Iran hostage crisis
Iran–Iraq War
Halabja chemical attack
Operation Opera
Grand Mosque seizure
Lebanese Civil War
Sabra and Shatila massacre
1983 Beirut barracks bombings
2020 Beirut explosion
Camp David Accords
Assassination of Yitzhak Rabin
First Intifada
Second Intifada
Gulf War
Invasion of Kuwait
Kuwaiti oil fires
Highway of Death
2003 invasion of Iraq
Iraq War
Battle of Baghdad (2003)
Execution of Saddam Hussein
Capture of Saddam Hussein
2006 Lebanon War
Syrian civil war
Battle of Aleppo (2012–2016)
Fall of Damascus (2024)
Ghouta chemical attack
Siege of Kobani
Sinjar massacre
Gaza war
October 7 attacks
Battle of Raqqa (2017)
Yemeni civil war (2014–present)
Battle of Aden (2015)
2003 Bam earthquake
1990 Manjil–Rudbar earthquake
1978 Tabas earthquake
2023 Turkey–Syria earthquakes
1999 İzmit earthquake
2016 Turkish coup attempt
Mahsa Amini protests
Assassination of Qasem Soleimani
Ukraine International Airlines Flight 752
Twelve-Day War
2024 Iran–Israel conflict
2025 United States strikes on Iranian nuclear sites
2015 Mina stampede
Burj Khalifa
2022 FIFA World Cup final
2022 FIFA World Cup
Expo 2020
Suez Canal
2021 Suez Canal obstruction
526 Antioch earthquake
1138 Aleppo earthquake
Persepolis | k=building
Göbekli Tepe | d=~-9500 ; k=building
Hagia Sophia
Blue Mosque, Istanbul | d=1609/1617 ; k=building
Dome of the Rock
Battle of the Kondurcha River
Siege of Isfahan
Nader Shah's invasion of India
1948 Ashgabat earthquake
Battle of Geok Tepe
Dissolution of the Soviet Union
First Nagorno-Karabakh War
Second Nagorno-Karabakh War
1988 Armenian earthquake
Russo-Georgian War
"""
AFRICA = """
Narmer | t=Egypt becomes one kingdom ; d=~-3100 ; p=Memphis, Egypt ; k=founding ; w=first pharaoh unification
Battle of Actium
Battle of the Nile
Library of Alexandria
Lighthouse of Alexandria | d=~-280 ; k=building ; w=pharos
Alexandria | t=Alexandria is founded ; d=-331 ; k=founding
Battle of Zama
Third Punic War
Siege of Carthage (Third Punic War)
Carthage | t=Carthage is founded ; d=~-814 ; k=founding
Obelisk of Axum | d=~350 ; k=building ; p=Axum
Church of Saint George, Lalibela | d=~1200 ; k=building
Great Zimbabwe | d=~1100 ; k=building
Great Mosque of Djenné
Battle of Kirina
Mansa Musa | t=Pilgrimage of Mansa Musa ; d=1324 ; p=Mecca ; k=expedition ; w=mali hajj timbuktu
Battle of Tondibi
Battle of Wayna Daga
Battle of Mbwila
Battle of Alcácer Quibir
Elmina Castle
Battle of Isandlwana
Battle of Rorke's Drift
Battle of Ulundi
Battle of Blood River
Great Trek | d=1836 ; p=Bloemfontein ; k=expedition
Anglo-Zulu War
First Boer War
Second Boer War
Siege of Mafeking
Siege of Ladysmith
Battle of Majuba Hill
Witwatersrand Gold Rush
Battle of Adwa
Second Italo-Ethiopian War
Battle of Omdurman
Siege of Khartoum
Mahdist War
Fashoda Incident
Berlin Conference
Herero and Nama genocide
Maji Maji Rebellion
Anglo-Ashanti wars
War of the Golden Stool
Anglo-Zanzibar War
Benin Expedition of 1897
Atrocities in the Congo Free State
French conquest of Algeria
Algerian War
Battle of Algiers (1956–1957)
Rif War
Battle of Annual
First Battle of El Alamein
Second Battle of El Alamein
Siege of Tobruk
Battle of Kasserine Pass
Operation Torch
Mau Mau rebellion
Sharpeville massacre
Soweto uprising
Rivonia Trial | d=1963-10/1964-06 ; p=Pretoria ; k=trial ; w=mandela
Nelson Mandela | t=Nelson Mandela walks free ; d=1990-02-11 ; p=Drakenstein Correctional Centre ; k=politics ; w=apartheid prison release
1994 South African general election
1995 Rugby World Cup final
2010 FIFA World Cup
2010 FIFA World Cup final
Marikana massacre
2021 South African unrest
Congo Crisis
Assassination of Patrice Lumumba
First Congo War
Second Congo War
The Rumble in the Jungle | w=ali foreman kinshasa
1976 Zaire Ebola virus outbreak
Western African Ebola epidemic
Nigerian Civil War
Nigerian Civil War | w=biafra
1966 Nigerian coup d'état
Chibok schoolgirls kidnapping
Boko Haram insurgency
End SARS
Rwandan genocide
Assassination of Juvénal Habyarimana and Cyprien Ntaryamira
Ikiza
Uganda–Tanzania War
Operation Entebbe
Zanzibar Revolution
1998 United States embassy bombings
Westgate shopping mall attack
Garissa University College attack
2007–2008 Kenyan crisis
Battle of Mogadishu (1993)
Somali Civil War
14 October 2017 Mogadishu bombings
1983–1985 famine in Ethiopia
Live Aid
Ethiopian Revolution
Eritrean War of Independence
Eritrean–Ethiopian War
Tigray war
Grand Ethiopian Renaissance Dam
Ogaden War
First Sudanese Civil War
Second Sudanese Civil War
War in Darfur
Sudanese civil war (2023–present)
El Fasher massacre
South Sudanese Civil War
2011 South Sudanese independence referendum
2011 Egyptian revolution
Egyptian revolution of 1952
Assassination of Anwar Sadat
Luxor massacre
Tunisian revolution
Killing of Muammar Gaddafi
Battle of Tripoli (2011)
Storm Daniel
2023 Marrakesh–Safi earthquake
1960 Agadir earthquake
Green March
In Amenas hostage crisis
Mali War
Battle of Timbuktu
First Liberian Civil War
Sierra Leone Civil War
Guinea-Bissau War of Independence
Angolan Civil War
Angolan War of Independence
Battle of Cuito Cuanavale
Mozambican War of Independence
Mozambican Civil War
Cyclone Idai
Cyclone Freddy
Rhodesian Bush War
2017 Zimbabwean coup d'état
Lake Nyos disaster
MV Le Joola | t=Sinking of MV Le Joola ; d=2002-09-26 ; k=shipwreck
Malagasy Uprising
Chilembwe uprising
Casablanca Conference
Aswan High Dam
Aswan Dam
Abu Simbel | d=~-1264 ; k=building ; w=ramesses temple
Tutankhamun | t=Tutankhamun's tomb is opened ; d=1922-11 ; p=Valley of the Kings ; k=science ; w=king tut howard carter tomb
Rosetta Stone | t=The Rosetta Stone is found ; d=1799-07 ; p=Rosetta ; k=science
Lucy (Australopithecus) | t=Lucy is found ; d=1974-11-24 ; p=Hadar, Ethiopia ; k=science ; w=fossil human ancestor
2019 Africa Cup of Nations final
Kariba Dam | d=1959 ; k=building
Christiaan Barnard | t=First human heart transplant ; d=1967-12-03 ; p=Groote Schuur Hospital ; k=science ; w=heart transplant barnard cape town
"""
AMERICAS = """
Teotihuacan | d=~100 ; k=founding ; t=Teotihuacan grows into a city
Chichen Itza | d=~600 ; k=founding ; t=Chichen Itza grows into a city ; w=maya
Machu Picchu
Tikal
Cahokia | d=~1050 ; k=founding ; t=Cahokia grows into a city
Voyages of Christopher Columbus
Christopher Columbus | t=Columbus reaches the Americas ; d=1492-10-12 ; p=San Salvador Island ; k=expedition ; w=columbus america 1492 discovery bahamas
L'Anse aux Meadows | t=Norse people live at L'Anse aux Meadows ; d=1021 ; k=expedition ; w=vikings america leif erikson vinland
Treaty of Tordesillas
Fall of Tenochtitlan
La Noche Triste
Cholula massacre
Battle of Otumba
Battle of Cajamarca
Siege of Cusco
Atahualpa | t=Execution of Atahualpa ; d=1533 ; p=Cajamarca ; k=event ; w=inca pizarro
Spanish conquest of the Inca Empire
Magellan expedition | w=around the world first circumnavigation elcano
Tenochtitlan | t=Tenochtitlan is founded ; d=1325 ; k=founding ; w=aztec mexico city
Roanoke Colony
Jamestown, Virginia | t=Jamestown is founded ; d=1607 ; k=founding
Mayflower | t=The Mayflower reaches America ; d=1620-11 ; p=Provincetown, Massachusetts ; k=expedition ; w=pilgrims plymouth
Pequot War
King Philip's War
Salem witch trials
Battle of Cartagena de Indias
Haitian Revolution
Battle of Vertières
French and Indian War
Battle of the Plains of Abraham
Boston Massacre
Boston Tea Party
American Revolutionary War
Battles of Lexington and Concord
Battle of Bunker Hill
United States Declaration of Independence
Battles of Saratoga
Siege of Yorktown
Louisiana Purchase
Lewis and Clark Expedition
War of 1812
Burning of Washington
Battle of New Orleans
Mexican War of Independence
Cry of Dolores
Spanish American wars of independence
Battle of Boyacá
Battle of Carabobo
Battle of Ayacucho
Battle of Maipú
Battle of Chacabuco
Crossing of the Andes
Battle of Junín
May Revolution
Argentine Declaration of Independence
Independence of Brazil
Battle of the Alamo
Battle of San Jacinto
Trail of Tears | d=1830/1850 ; p=Tahlequah, Oklahoma ; k=event ; w=cherokee
Mexican–American War
Battle of Chapultepec
California gold rush
American Civil War
Battle of Fort Sumter
Battle of Antietam
Battle of Gettysburg
Siege of Vicksburg
Battle of Appomattox Court House
Sherman's March to the Sea
Emancipation Proclamation
Assassination of Abraham Lincoln
First transcontinental railroad
Great Chicago Fire
Battle of the Little Bighorn
Wounded Knee Massacre
Paraguayan War
Battle of Tuyutí
War of the Pacific
Battle of Angamos
Battle of Puebla
Second French intervention in Mexico
Chaco War
War of Canudos
Mexican Revolution
Tlatelolco massacre
1968 Summer Olympics
1985 Mexico City earthquake
2017 Puebla earthquake
Spanish–American War
Battle of San Juan Hill
USS Maine (1889)
Panama Canal
Galveston hurricane
1900 Galveston hurricane
1906 San Francisco earthquake
1902 eruption of Mount Pelée
Triangle Shirtwaist Factory fire
Halifax Explosion
Great Molasses Flood
Tulsa race massacre
Wall Street crash of 1929
Dust Bowl
Hindenburg disaster
Empire State Building
Statue of Liberty
Golden Gate Bridge
Brooklyn Bridge
Hoover Dam
Mount Rushmore | d=1927/1941 ; k=building
Trinity (nuclear test)
Manhattan Project
Chicago Pile-1 | t=Chicago Pile-1, the first nuclear reactor ; d=1942-12-02 ; k=science
Cuban Revolution
Attack on the Moncada Barracks
Bay of Pigs Invasion
Cuban Missile Crisis
Assassination of John F. Kennedy
March on Washington for Jobs and Freedom
Selma to Montgomery marches
Montgomery bus boycott
Assassination of Martin Luther King Jr.
Assassination of Malcolm X
Stonewall riots
Woodstock
Kent State shootings
Watergate scandal
Three Mile Island accident
1980 eruption of Mount St. Helens
Murder of John Lennon
Space Shuttle Challenger disaster
Space Shuttle Columbia disaster
Waco siege
Oklahoma City bombing
1992 Los Angeles riots
1996 Summer Olympics
Columbine High School massacre
September 11 attacks | w=9/11 twin towers world trade center
Hurricane Katrina
Hurricane Sandy
Hurricane Maria
Hurricane Harvey
Deepwater Horizon oil spill
US Airways Flight 1549
Boston Marathon bombing
Sandy Hook Elementary School shooting
Orlando nightclub shooting
2017 Las Vegas shooting
Murder of George Floyd
January 6 United States Capitol attack
2023 Hawaii wildfires
January 2025 Southern California wildfires
Attempted assassination of Donald Trump in Pennsylvania
Francis Scott Key Bridge collapse
Astroworld Festival crowd crush
Assassination of Charlie Kirk
2025 Potomac River mid-air collision
Exxon Valdez oil spill
1964 Alaska earthquake
Klondike Gold Rush
1960 Valdivia earthquake
2010 Chile earthquake
1973 Chilean coup d'état
2010 Copiapó mining accident
2010 Haiti earthquake
2021 Haiti earthquake
Assassination of Jovenel Moïse
1970 Ancash earthquake
2007 Peru earthquake
Armero tragedy
La Violencia
Bogotazo
Killing of Pablo Escobar
Tenerife airport disaster
Jonestown | t=Jonestown deaths ; d=1978-11-18 ; k=massacre
Falklands War
Sinking of ARA General Belgrano
1976 Argentine coup d'état
AMIA bombing
1986 FIFA World Cup
1986 FIFA World Cup final
1978 FIFA World Cup final
1950 FIFA World Cup
1930 FIFA World Cup
1930 FIFA World Cup final
1970 FIFA World Cup final
Uruguay v Brazil (1950 FIFA World Cup)
2014 FIFA World Cup final
Brazil v Germany (2014 FIFA World Cup)
2016 Summer Olympics
Brumadinho dam disaster
Mariana dam disaster
Christ the Redeemer (statue)
Brasília
Itaipu Dam | d=1984 ; k=building
Rock in Rio | t=The first Rock in Rio ; d=1985-01-11 ; p=Rio de Janeiro ; k=concert
Candelária massacre
Kiss nightclub fire
2023 Brazilian Congress attack
1964 Brazilian coup d'état
Uruguayan Air Force Flight 571
Nicaraguan Revolution
1972 Nicaragua earthquake
Salvadoran Civil War
El Mozote massacre
Óscar Romero | t=Assassination of Óscar Romero ; d=1980-03-24 ; p=San Salvador ; k=assassination
Guatemalan Civil War
1954 Guatemalan coup d'état
Hurricane Mitch
Football War
United States invasion of Panama
United States invasion of Grenada
2026 United States strikes in Venezuela
2024 Venezuelan presidential election
Che Guevara | t=Che Guevara is killed ; d=1967-10-09 ; p=La Higuera ; k=event ; w=bolivia death execution
Rebellion of Túpac Amaru II
Battle of Vuelta de Obligado
2026 FIFA World Cup
2026 FIFA World Cup final
Expo 67
1976 Summer Olympics
2010 Winter Olympics
CN Tower
Overthrow of the Hawaiian Kingdom
"""
EUROPE = """
Stonehenge
Trojan War
Battle of Marathon
Battle of Thermopylae
Battle of Salamis
Battle of Plataea
Parthenon
Peloponnesian War
Battle of Chaeronea (338 BC)
Founding of Rome
Rome | t=The founding of Rome, by tradition ; d=-753 ; k=founding ; w=romulus
Battle of Cannae
Battle of Lake Trasimene
Third Servile War
Battle of Alesia
Assassination of Julius Caesar
Battle of the Teutoburg Forest
Great Fire of Rome
Eruption of Mount Vesuvius in 79 AD | w=pompeii
Colosseum | d=80 ; k=building ; w=coliseum
Pantheon, Rome
Battle of the Milvian Bridge
First Council of Nicaea
Edict of Milan | d=313 ; p=Milan ; k=politics
Battle of Adrianople
Sack of Rome (410)
Battle of the Catalaunian Plains
Fall of the Western Roman Empire
Battle of Tours
Charlemagne | t=Charlemagne is crowned emperor ; d=800-12-25 ; p=St. Peter's Basilica ; k=politics ; w=coronation
Battle of Hastings
Council of Clermont
First Crusade
Third Crusade
Sack of Constantinople
Fourth Crusade
Magna Carta | d=1215-06-15 ; p=Runnymede ; k=treaty
Battle of Legnica
Battle on the Ice
Battle of Bouvines
Battle of Las Navas de Tolosa
Battle of Bannockburn
Black Death
Hundred Years' War
Battle of Crécy
Battle of Agincourt
Siege of Orléans (1428–1429)
Joan of Arc | t=Joan of Arc is burned at the stake ; d=1431-05-30 ; p=Rouen ; k=event ; w=execution
Battle of Grunwald
Battle of Kosovo
Battle of Bosworth Field
Printing press | t=Gutenberg's printing press ; d=~1450 ; p=Mainz ; k=science ; w=gutenberg printing book
Granada War
Ninety-five Theses | t=Martin Luther's Ninety-five Theses ; d=1517-10-31 ; p=All Saints' Church, Wittenberg ; k=event ; w=luther reformation wittenberg
Diet of Worms (1521)
Siege of Vienna (1529)
Battle of Vienna
Siege of Szigetvár
Battle of Lepanto
Battle of Mohács
Great Siege of Malta
Spanish Armada
St. Bartholomew's Day massacre
Gunpowder Plot
Thirty Years' War
Defenestrations of Prague
Peace of Westphalia
Execution of Charles I
Great Fire of London
Great Plague of London
Glorious Revolution
Battle of the Boyne
Battle of Poltava
Saint Petersburg | t=Saint Petersburg is founded ; d=1703-05-27 ; k=founding ; w=peter the great
1755 Lisbon earthquake
Partitions of Poland
Storming of the Bastille
French Revolution
Execution of Louis XVI
Reign of Terror
Women's March on Versailles
Napoleonic Wars
Battle of Trafalgar
Battle of Austerlitz
French invasion of Russia
Battle of Borodino
Battle of Leipzig
Battle of Waterloo
Congress of Vienna
Peterloo Massacre
Battle of Navarino
Greek War of Independence
Great Famine (Ireland)
Revolutions of 1848
Great Exhibition
Crimean War
Siege of Sevastopol (1854–1855)
Charge of the Light Brigade
Expedition of the Thousand
Battle of Solferino
Battle of Sedan
Paris Commune
Franco-Prussian War
Eiffel Tower
1896 Summer Olympics
1908 Messina earthquake
Sinking of the Titanic | w=iceberg ship rms titanic
Assassination of Archduke Franz Ferdinand | w=sarajevo
World War I
First Battle of the Marne
Battle of Tannenberg
Second Battle of Ypres
Sinking of the RMS Lusitania
Battle of Verdun
Battle of the Somme
Battle of Jutland
Battle of Passchendaele
Armistice of 11 November 1918
Christmas truce
Easter Rising
Russian Revolution
October Revolution
Bloody Sunday (1905)
Murder of the Romanov family
Russian Civil War
Treaty of Versailles
Spanish flu
Irish War of Independence
March on Rome
Beer Hall Putsch
Reichstag fire
Night of the Long Knives
1936 Summer Olympics
Kristallnacht
Holodomor
Spanish Civil War
Bombing of Guernica
Munich Agreement
World War II | w=ww2 wwii second world war
Invasion of Poland
Battle of France
Dunkirk evacuation
Battle of Britain
The Blitz
Operation Barbarossa
Siege of Leningrad
Battle of Moscow
Battle of Stalingrad
Battle of Kursk
The Holocaust
Babi Yar
Warsaw Ghetto Uprising
Warsaw Uprising
Normandy landings | w=d-day dday
Operation Overlord
Battle of Monte Cassino
Liberation of Paris
Battle of the Bulge
Bombing of Dresden
Yalta Conference
Potsdam Conference
Battle of Berlin
Death of Adolf Hitler
Death of Benito Mussolini
Victory in Europe Day | d=1945-05-08 ; p=Berlin ; k=event ; w=ve day world war 2 ends
Nuremberg trials
Katyn massacre
Berlin Blockade
Hungarian Revolution of 1956
Berlin Wall | t=The Berlin Wall is built ; d=1961-08-13 ; k=politics ; w=cold war
Fall of the Berlin Wall
Prague Spring
Warsaw Pact invasion of Czechoslovakia
May 68
Carnation Revolution
Bloody Sunday (1972)
The Troubles
Munich massacre
1966 FIFA World Cup final
Aberfan disaster
Vajont Dam
Seveso disaster
Chernobyl disaster
Pan Am Flight 103
Heysel Stadium disaster
Hillsborough disaster
Romanian revolution
Velvet Revolution
Bosnian War
Siege of Sarajevo
Srebrenica massacre
Kosovo War
NATO bombing of Yugoslavia
MS Estonia | t=Sinking of MS Estonia ; d=1994-09-28 ; k=shipwreck
Kursk submarine disaster
Death of Diana, Princess of Wales
Good Friday Agreement
Beslan school siege
Moscow theater hostage crisis
2004 Madrid train bombings
7 July 2005 London bombings
2010 eruptions of Eyjafjallajökull
2011 Norway attacks
2012 Summer Olympics
2014 Winter Olympics
Revolution of Dignity
Annexation of Crimea by the Russian Federation
Malaysia Airlines Flight 17
Charlie Hebdo shooting
November 2015 Paris attacks
2016 Nice truck attack
2016 Brussels bombings
Manchester Arena bombing
Grenfell Tower fire
Notre-Dame fire
Notre-Dame de Paris fire
2016 United Kingdom European Union membership referendum
Russian invasion of Ukraine
Bucha massacre
Siege of Mariupol
Battle of Bakhmut
Battle of Kyiv (2022)
Destruction of the Kakhovka Dam
Wagner Group rebellion
Death and state funeral of Elizabeth II
Coronation of Charles III and Camilla
Coronation of Elizabeth II
Germanwings Flight 9525
2024 Summer Olympics
2024 Crocus City Hall attack
Crocus City Hall attack
Costa Concordia disaster
2021 European floods
October 2024 Spain floods
2025 Iberian Peninsula blackout
Big Ben | d=1859-05-31 ; k=building
Leaning Tower of Pisa | d=1173/1372 ; k=building
Sagrada Família
Sistine Chapel ceiling
St. Peter's Basilica
Palace of Versailles
Channel Tunnel
Alhambra | d=1238 ; k=building
Neuschwanstein Castle
Sydney Opera House
"""
OCEANIA = """
Treaty of Waitangi
Musket Wars
New Zealand Wars
First voyage of James Cook
First Fleet
Sydney | t=Sydney is founded ; d=1788-01-26 ; k=founding ; w=first fleet australia day
Mutiny on the Bounty
Death of James Cook
Eureka Rebellion
Burke and Wills expedition
Black War
Myall Creek massacre
Federation of Australia | d=1901-01-01 ; p=Centennial Park, New South Wales ; k=politics
Sydney Harbour Bridge
Bombing of Darwin
Kokoda Track campaign
Battle of the Coral Sea
Guadalcanal campaign
Battle of Tarawa
Battle of Saipan
Battle of Peleliu
Battle of Milne Bay
Castle Bravo
Operation Crossroads
1931 Hawke's Bay earthquake
2011 Christchurch earthquake
Christchurch mosque shootings
Mount Erebus disaster
Sinking of the Rainbow Warrior
2000 Summer Olympics
Port Arthur massacre (Australia)
Cyclone Tracy
Black Saturday bushfires
2019–20 Australian bushfire season | t=Australian bushfires of 2019 to 2020 ; d=2019/2020 ; p=Batemans Bay ; k=fire ; w=black summer
2022 Hunga Tonga–Hunga Ha'apai eruption and tsunami
2019 Whakaari / White Island eruption
Bougainville conflict
1998 Papua New Guinea earthquake
2009 Samoa earthquake and tsunami
Easter Island | t=Europeans reach Easter Island ; d=1722-04-05 ; k=expedition ; w=rapa nui roggeveen moai
2025 Bondi Beach shooting
Amundsen's South Pole expedition | w=first south pole
Terra Nova Expedition | w=scott south pole
Imperial Trans-Antarctic Expedition | w=shackleton endurance
Antarctic Treaty System
"""
SCIENCE = """
Apollo 11 | t=Apollo 11, first people on the Moon ; k=spaceflight ; w=moon landing neil armstrong buzz aldrin
Apollo 8 | k=spaceflight
Apollo 13 | k=spaceflight
Apollo 17 | k=spaceflight
Apollo 1 | k=spaceflight
Apollo–Soyuz
Sputnik 1 | k=spaceflight ; w=first satellite
Sputnik 2 | k=spaceflight ; w=laika dog
Vostok 1 | k=spaceflight ; w=yuri gagarin first human in space
Vostok 6 | k=spaceflight ; w=valentina tereshkova first woman in space
Voskhod 2 | k=spaceflight ; w=leonov first spacewalk
Luna 2 | k=spaceflight
Luna 9 | k=spaceflight
Voyager 1 | k=spaceflight
Voyager 2 | k=spaceflight
Viking 1 | k=spaceflight ; w=mars
Pioneer 10 | k=spaceflight
Hubble Space Telescope | k=spaceflight
James Webb Space Telescope | k=spaceflight
International Space Station | k=spaceflight
STS-1 | k=spaceflight ; w=first space shuttle columbia
Curiosity (rover) | k=spaceflight ; w=mars
Perseverance (rover) | k=spaceflight ; w=mars
Falcon 9 flight 20 | k=spaceflight ; w=spacex first landing booster
SpaceX Starship integrated flight test 1 | k=spaceflight
Artemis I | k=spaceflight
Artemis II | k=spaceflight
Shenzhou 5 | k=spaceflight ; w=yang liwei
Explorer 1 | k=spaceflight
Freedom 7 | k=spaceflight
Friendship 7 | k=spaceflight ; w=mercury-atlas 6 john glenn
Mercury-Redstone 3 | k=spaceflight
Mercury-Atlas 6 | k=spaceflight
Soyuz 1 | k=spaceflight
Soyuz 11 | k=spaceflight
Soyuz T-11 | k=spaceflight ; w=rakesh sharma india first indian in space
Salyut 1 | k=spaceflight
Mir | k=spaceflight
Rosetta (spacecraft) | k=spaceflight
New Horizons | k=spaceflight ; w=pluto
Cassini–Huygens | k=spaceflight ; w=saturn
Beresheet | k=spaceflight
Hayabusa | k=spaceflight
Axiom Mission 4 | k=spaceflight ; w=shubhanshu shukla india
Wright Flyer | t=The first powered flight ; d=1903-12-17 ; p=Wright Brothers National Memorial ; k=science ; w=wright brothers plane kitty hawk airplane aeroplane
Montgolfier brothers | t=First people fly in a balloon ; d=1783-11-21 ; p=Château de la Muette ; k=science ; w=montgolfier balloon hot air
Spirit of St. Louis | t=Lindbergh flies alone across the Atlantic ; d=1927-05-20 ; p=Roosevelt Field (airport) ; k=expedition ; w=lindbergh atlantic flight
Transatlantic flight of Alcock and Brown | k=expedition
Amelia Earhart | t=Amelia Earhart disappears ; d=1937-07-02 ; p=Howland Island ; k=expedition ; w=earhart plane lost
Concorde | t=First flight of Concorde ; d=1969-03-02 ; p=Toulouse–Blagnac Airport ; k=science ; w=supersonic plane
Bell X-1 | t=First flight faster than sound ; d=1947-10-14 ; p=Edwards Air Force Base ; k=science ; w=chuck yeager sound barrier
Boeing 747 | t=First flight of the Boeing 747 ; d=1969-02-09 ; p=Paine Field ; k=science ; w=jumbo jet
Airbus A380 | t=First flight of the Airbus A380 ; d=2005-04-27 ; p=Toulouse–Blagnac Airport ; k=science
Liverpool and Manchester Railway | t=The first railway between two cities opens ; d=1830-09-15 ; p=Liverpool ; k=science ; w=train steam rocket stephenson
Stockton and Darlington Railway | t=The first public railway with steam trains opens ; d=1825-09-27 ; p=Darlington ; k=science ; w=train steam
Metropolitan Railway | t=The first underground railway opens ; d=1863-01-10 ; p=London Paddington station ; k=science ; w=london tube metro
Alexander Graham Bell | t=The first telephone call ; d=1876-03-10 ; p=Boston ; k=science ; w=bell telephone watson phone
Samuel Morse | t=The first long telegraph message in the United States ; d=1844-05-24 ; p=Washington, D.C. ; k=science ; w=morse telegraph
Transatlantic telegraph cable | t=The first telegraph cable across the Atlantic ; d=1858 ; p=Valentia Island ; k=science
Guglielmo Marconi | t=First radio signal across the Atlantic ; d=1901-12-12 ; p=Signal Hill, St. John's ; k=science ; w=marconi radio wireless
Incandescent light bulb | t=Edison's light bulb ; d=1879 ; p=Menlo Park, New Jersey ; k=science ; w=edison electric lamp
Benz Patent-Motorwagen | t=The first car ; d=1886 ; p=Mannheim ; k=science ; w=benz automobile car
Penicillin | t=Discovery of penicillin ; d=1928 ; p=St Mary's Hospital, London ; k=science ; w=alexander fleming antibiotic
Smallpox vaccine | t=The first vaccine ; d=1796 ; p=Berkeley, Gloucestershire ; k=science ; w=jenner smallpox vaccination
1854 Broad Street cholera outbreak | w=john snow
X-ray | t=Discovery of X-rays ; d=1895-11-08 ; p=Würzburg ; k=science ; w=rontgen roentgen
Radium | t=Discovery of radium ; d=1898-12 ; p=Paris ; k=science ; w=marie curie
Nucleic acid double helix | t=The shape of DNA ; d=1953 ; p=Cavendish Laboratory ; k=science ; w=watson crick franklin double helix gene
Dolly (sheep) | t=Dolly the sheep, the first cloned mammal from an adult cell ; d=1996-07-05 ; p=Roslin Institute ; k=science ; w=clone
Louise Brown | t=The first baby from IVF ; d=1978-07-25 ; p=Royal Oldham Hospital ; k=science ; w=test tube baby
World Wide Web | t=The World Wide Web is invented ; d=1989 ; p=CERN ; k=science ; w=tim berners-lee internet website
ARPANET | t=The first message on ARPANET ; d=1969-10-29 ; p=University of California, Los Angeles ; k=science ; w=internet first
Transistor | t=The first transistor ; d=1947-12 ; p=Bell Labs ; k=science
ENIAC | t=ENIAC, an early electronic computer ; d=1945 ; p=University of Pennsylvania ; k=science ; w=computer
Large Hadron Collider | t=The Higgs boson is found ; d=2012-07-04 ; p=CERN ; k=science ; w=higgs boson lhc particle
First observation of gravitational waves | p=LIGO ; k=science
Galileo Galilei | t=Galileo sees the moons of Jupiter ; d=1610-01 ; p=Padua ; k=science ; w=telescope galileo
Philosophiæ Naturalis Principia Mathematica | t=Newton publishes the Principia ; d=1687-07-05 ; p=London ; k=science ; w=isaac newton gravity
On the Origin of Species | t=Darwin publishes On the Origin of Species ; d=1859-11-24 ; p=London ; k=science ; w=charles darwin evolution
Second voyage of HMS Beagle | w=darwin ; k=expedition ; p=Plymouth
Annus mirabilis papers | t=Einstein's year of wonders ; d=1905 ; p=Bern ; k=science ; w=einstein relativity e=mc2
Eddington experiment | k=science
Nuclear fission | t=Discovery of nuclear fission ; d=1938-12 ; p=Berlin ; k=science ; w=otto hahn meitner
Rutherford model | t=Rutherford finds the nucleus of the atom ; d=1911 ; p=University of Manchester ; k=science
Watt steam engine | t=James Watt's steam engine ; d=1776 ; p=Birmingham ; k=science ; w=industrial revolution
Gregor Mendel | t=Mendel's peas and the rules of heredity ; d=1865 ; p=Brno ; k=science ; w=genetics
Louis Pasteur | t=The first rabies vaccine ; d=1885-07-06 ; p=Paris ; k=science ; w=pasteur rabies
Human Genome Project | t=The Human Genome Project is declared complete ; d=2003-04-14 ; p=Bethesda, Maryland ; k=science ; w=dna gene
Smallpox | t=Smallpox is declared gone ; d=1980 ; p=Geneva ; k=science ; w=eradicated who
Polio vaccine | t=Polio vaccine is declared safe and effective ; d=1955-04-12 ; p=Ann Arbor, Michigan ; k=science ; w=salk polio
Deep Blue versus Garry Kasparov | t=Deep Blue beats Garry Kasparov at chess ; d=1997-05-11 ; p=New York City ; k=science ; w=chess computer ibm
AlphaGo versus Lee Sedol | k=science ; w=go ai deepmind
iPhone (1st generation) | t=The first iPhone is shown ; d=2007-01-09 ; p=Moscone Center ; k=science ; w=apple steve jobs smartphone
Google | t=Google is founded ; d=1998-09-04 ; p=Menlo Park, California ; k=science ; w=search larry page sergey brin
Wreck of the Titanic | k=science
Trieste (bathyscaphe) | t=First dive to the deepest point of the sea ; d=1960-01-23 ; p=Challenger Deep ; k=expedition ; w=mariana trench piccard
Hiram Bingham III | t=Hiram Bingham shows Machu Picchu to the world ; d=1911-07-24 ; p=Machu Picchu ; k=expedition
Troy | t=Schliemann digs at Troy ; d=1871 ; k=science
Terracotta Army | t=The Terracotta Army is found ; d=1974 ; k=science ; w=xi'an warriors
Dead Sea Scrolls | t=The Dead Sea Scrolls are found ; d=1947 ; p=Qumran Caves ; k=science
Lascaux | t=The cave paintings of Lascaux are found ; d=1940-09-12 ; k=science
Marco Polo | t=Marco Polo sets out for China ; d=1271 ; p=Venice ; k=expedition
Ibn Battuta | t=Ibn Battuta sets out from Tangier ; d=1325 ; p=Tangier ; k=expedition
Xuanzang | t=Xuanzang sets out for India ; d=~629 ; p=Xi'an ; k=expedition ; w=hiuen tsang buddhist monk
Northwest Passage | t=First ship through the Northwest Passage ; d=1903/1906 ; p=Gjoa Haven ; k=expedition ; w=amundsen gjoa
Franklin's lost expedition | k=expedition
Robert Peary | t=Peary says he has reached the North Pole ; d=1909-04-06 ; p=North Pole ; k=expedition
David Livingstone | t=Stanley finds Livingstone ; d=1871 ; p=Ujiji ; k=expedition ; w=dr livingstone i presume
Victoria Falls | t=Livingstone sees Victoria Falls ; d=1855-11 ; k=expedition
The Beatles on The Ed Sullivan Show | d=1964-02-09 ; p=New York City ; k=culture
The Rite of Spring | t=First night of The Rite of Spring ; d=1913-05-29 ; p=Théâtre des Champs-Élysées ; k=culture ; w=stravinsky riot ballet
Auguste and Louis Lumière | t=The first public film show with paid seats ; d=1895-12-28 ; p=Paris ; k=culture ; w=lumiere cinema movie
Symphony No. 9 (Beethoven) | t=First night of Beethoven's Ninth Symphony ; d=1824-05-07 ; p=Vienna ; k=culture ; w=beethoven ninth
Disneyland | t=Disneyland opens ; d=1955-07-17 ; k=culture ; w=disney
Monterey International Pop Festival
Altamont Free Concert
Isle of Wight Festival 1970
Glastonbury Festival | t=The first Glastonbury Festival ; d=1970-09-19 ; k=culture
Mona Lisa | t=The Mona Lisa is stolen ; d=1911-08-21 ; p=Louvre ; k=culture ; w=theft louvre
2025 Louvre heist
"""
OTHERS = """
2009 swine flu pandemic
Second Vatican Council
First Vatican Council
George Floyd protests
Hurricane Irma
Reconquista
First Council of the Lateran
Second Council of the Lateran
Third Council of the Lateran
Fourth Council of the Lateran
Fifth Council of the Lateran
First Council of Lyon
Fourth Council of Constantinople (Catholic Church)
1972 visit by Richard Nixon to China
Dersim massacre
Kazakh famine of 1930–1933
1990s North Korean famine
Hong Kong flu
Persian Constitutional Revolution
Myanmar civil war (2021–present)
White Ship disaster
Vel' d'Hiv roundup
Road to Canossa
Alma-Ata Protocol
Minsk Protocol
2002–2004 SARS outbreak
Nanchang Uprising
Geneva Conventions
Boxer Protocol
Hurricane Andrew
Hurricane Ike
Hurricane Wilma
Hurricane Michael
Hurricane Dorian
Hurricane Milton
Treaty of Gulistan
Operation Ichi-Go
Battle of Vasylkiv
Finnish Declaration of Independence
Austrian Civil War
2011 East Africa drought
Second Taiwan Strait Crisis
Treaty of Campo Formio
Division of Korea
Nazi seizure of power
Japan–Korea Treaty of 1910
Soviet famine of 1930–1933
Madrid Conference of 1991
Battle of the Caucasus
Endurance (1912 ship)
Hague Conventions of 1899 and 1907
Venera 7
Luna 16
Lunokhod 1
Venera 9
Mars 3
Spirit (rover)
Opportunity (rover)
Peaceful Revolution
Cripps Mission
Simla Conference
1946 Cabinet Mission to India
Gandhi–Irwin Pact
Swadeshi movement
Khilafat Movement
Ghadar Movement
Santhal rebellion
Bihar famine of 1966–1967
1974 railway strike in India
"""
PARTS = [SOUTH_ASIA, ASIA, MIDDLE, AFRICA, AMERICAS, EUROPE, OCEANIA, SCIENCE, OTHERS]
INDEPENDENCE = """
Ghana:Accra:1957-03-06; Nigeria:Abuja>Lagos:1960-10-01; Kenya:Nairobi:1963-12-12; Tanzania>Tanganyika (1961–1964):Dar es Salaam:1961-12-09; Uganda:Kampala:1962-10-09; Zambia:Lusaka:1964-10-24; Zimbabwe:Harare:1980-04-18; Malawi:Lilongwe>Zomba, Malawi:1964-07-06; Botswana:Gaborone:1966-09-30; Lesotho:Maseru:1966-10-04; Eswatini:Mbabane:1968-09-06; Namibia:Windhoek:1990-03-21; Angola:Luanda:1975-11-11; Mozambique:Maputo:1975-06-25; Madagascar:Antananarivo:1960-06-26; Mauritius:Port Louis:1968-03-12; Seychelles:Victoria, Seychelles:1976-06-29; Comoros:Moroni, Comoros:1975-07-06; Djibouti:Djibouti (city):1977-06-27; Somalia:Mogadishu:1960-07-01; Eritrea:Asmara:1993-05-24; South Sudan:Juba:2011-07-09; Sudan:Khartoum:1956-01-01; Libya:Tripoli, Libya:1951-12-24; Tunisia:Tunis:1956-03-20; Algeria:Algiers:1962-07-05; Morocco:Rabat:1956; Mauritania:Nouakchott:1960-11-28; Mali:Bamako:1960-09-22; Niger:Niamey:1960-08-03; Chad:N'Djamena:1960-08-11; Senegal:Dakar:1960; The Gambia:Banjul:1965-02-18; Guinea:Conakry:1958-10-02; Guinea-Bissau:Bissau:1973-09-24; Sierra Leone:Freetown:1961-04-27; Liberia:Monrovia:1847-07-26; Ivory Coast:Abidjan:1960-08-07; Burkina Faso:Ouagadougou:1960-08-05; Togo:Lomé:1960-04-27; Benin:Porto-Novo:1960-08-01; Cameroon:Yaoundé:1960-01-01; Gabon:Libreville:1960-08; Republic of the Congo:Brazzaville:1960-08-15; Democratic Republic of the Congo:Kinshasa:1960-06-30; Central African Republic:Bangui:1960-08-13; Equatorial Guinea:Malabo:1968-10-12; Rwanda:Kigali:1962-07-01; Burundi:Bujumbura:1962-07-01; Cape Verde:Praia:1975-07-05; São Tomé and Príncipe:São Tomé:1975-07-12;
Pakistan:Karachi:1947-08-14; Sri Lanka:Colombo:1948-02-04; Myanmar:Yangon:1948-01-04; Maldives:Malé:1965-07-26; Singapore:Singapore:1965-08-09; Brunei:Bandar Seri Begawan:1984; Timor-Leste:Dili:2002-05-20; Philippines:Manila:1946-07-04; Cambodia:Phnom Penh:1953-11-09; Laos:Vientiane:1953-10-22; Mongolia:Ulaanbaatar:1921; Jordan:Amman:1946-05-25; Syria:Damascus:1946-04-17; Lebanon:Beirut:1943-11-22; Iraq:Baghdad:1932-10-03; Kuwait:Kuwait City:1961-06-19; Bahrain:Manama:1971; Qatar:Doha:1971-09-03; United Arab Emirates:Abu Dhabi:1971-12-02; Cyprus:Nicosia:1960; Kazakhstan:Almaty:1991-12-16; Uzbekistan:Tashkent:1991; Turkmenistan:Ashgabat:1991-10-27; Kyrgyzstan:Bishkek:1991-08-31; Tajikistan:Dushanbe:1991-09-09; Armenia:Yerevan:1991-09-21; Azerbaijan:Baku:1991; Georgia (country):Tbilisi:1991-04-09;
Fiji:Suva:1970-10-10; Papua New Guinea:Port Moresby:1975-09-16; Solomon Islands:Honiara:1978-07-07; Vanuatu:Port Vila:1980-07-30; Samoa:Apia:1962-01-01; Tonga:Nukuʻalofa:1970-06-04; Kiribati:South Tarawa:1979-07-12; Tuvalu:Funafuti:1978-10-01; Nauru:Yaren District:1968-01-31; Palau:Ngerulmud:1994-10-01;
Haiti:Gonaïves:1804-01-01; Jamaica:Kingston, Jamaica:1962-08-06; Trinidad and Tobago:Port of Spain:1962-08-31; Barbados:Bridgetown:1966-11-30; Guyana:Georgetown, Guyana:1966-05-26; Suriname:Paramaribo:1975-11-25; The Bahamas:Nassau, Bahamas:1973-07-10; Belize:Belmopan:1981-09-21; Paraguay:Asunción:1811; Uruguay:Montevideo:1825-08-25; Venezuela:Caracas:1811-07-05; Colombia:Bogotá:1810-07-20; Chile:Santiago:1818-02-12; Peru:Lima:1821-07-28; Ecuador:Quito:1822-05-24; Bolivia:Sucre:1825-08-06; Panama:Panama City:1903-11-03; Costa Rica:San José, Costa Rica:1821-09-15; Dominican Republic:Santo Domingo:1844-02-27;
Finland:Helsinki:1917-12-06; Estonia:Tallinn:1918-02-24; Latvia:Riga:1918-11-18; Lithuania:Vilnius:1918-02-16; Ukraine:Kyiv:1991-08-24; Belarus:Minsk:1991; Moldova:Chișinău:1991-08-27; Croatia:Zagreb:1991-06-25; Slovenia:Ljubljana:1991-06-25; North Macedonia:Skopje:1991; Montenegro:Podgorica:2006-06-03; Kosovo:Pristina:2008-02-17; Slovakia:Bratislava:1993-01-01; Czech Republic:Prague:1993-01-01; Malta:Valletta:1964-09-21; Iceland:Reykjavík:1944-06-17; Norway:Oslo:1905; Belgium:Brussels:1830; Bulgaria:Sofia>Veliko Tarnovo:1908-09-22; Albania:Vlorë:1912-11-28
"""
# where the list above needs a place that Wikidata does not give: article : article of the place
PLACE = """
Atrocities in the Congo Free State:Boma, Democratic Republic of the Congo;Hurricane Sandy:Brigantine, New Jersey;Good Friday Agreement:Belfast;Black July:Colombo;Louisiana Purchase:New Orleans;SpaceX Starship integrated flight test 1:SpaceX Starbase;Hijrah:Medina;Kuwaiti oil fires:Burgan field;Hurricane Mitch:Tegucigalpa;Reign of Terror:Paris;Battle of Rezang La:Rezang La;Noakhali riots:Noakhali District;Prague Spring:Prague;2021 South African unrest:Durban;Green Revolution in India:Ludhiana;Dust Bowl:Boise City, Oklahoma;2022 Pakistan floods:Sindh;2024 South Korean martial law crisis:Seoul;Sputnik 2:Baikonur Cosmodrome;Sputnik 1:Baikonur Cosmodrome;May 68:Paris;First Fleet:Botany Bay;Vellore Mutiny:Vellore Fort;Perry Expedition:Uraga, Kanagawa;Antarctic Treaty System:Washington, D.C.;2011 Cricket World Cup:Wankhede Stadium;Magellan expedition:Seville;Partitions of Poland:Warsaw;Franklin's lost expedition:King William Island;Cyclone Nargis:Labutta;1991 Bangladesh cyclone:Chittagong;2023–2025 Manipur violence:Imphal;STS-1:Kennedy Space Center;Revolutions of 1848:Paris;Third Anglo-Afghan War:Khyber Pass;1999 Odisha cyclone:Paradeep;January 2025 Southern California wildfires:Pacific Palisades, Los Angeles;Fall of the Western Roman Empire:Ravenna;Malaysia Airlines Flight 370:Kuala Lumpur International Airport;Great Chinese Famine:Xinyang;Operation Crossroads:Bikini Atoll;Castle Bravo:Bikini Atoll;Battle of Ridaniya:Cairo;Independence of Brazil:São Paulo;Indonesian mass killings of 1965–66:Jakarta;Great Famine of 1876–1878:Chennai;2025 India–Pakistan conflict:Line of Control;Benin Expedition of 1897:Benin City;Cyclone Freddy:Blantyre;2002 Gujarat violence:Ahmedabad;Transatlantic flight of Alcock and Brown:Clifden;Bataan Death March:Mariveles;Emancipation Proclamation:Washington, D.C.;Sykes–Picot Agreement:London;2010 Pakistan floods:Khyber Pakhtunkhwa;Explorer 1:Cape Canaveral Space Force Station;Night of the Long Knives:Berlin;Balfour Declaration:London;Boko Haram insurgency:Maiduguri;1973 Thai popular uprising:Bangkok;Warsaw Pact invasion of Czechoslovakia:Prague;Cyclone Fani:Puri district;2024 Men's T20 World Cup final:Kensington Oval;Wall Street crash of 1929:New York Stock Exchange;Hurricane Maria:San Juan, Puerto Rico;Watergate scandal:Watergate complex;Burke and Wills expedition:Melbourne;Hurricane Harvey:Houston;2020–2021 China–India skirmishes:Galwan River;2012 India blackouts:New Delhi;Kristallnacht:Berlin;Voskhod 2:Baikonur Cosmodrome;Invasion of Kuwait:Kuwait City;Great Trigonometrical Survey:Chennai;2022 Sri Lankan protests:Colombo;Battle of Tondibi:Gao;2015 South Indian floods:Chennai;2012 Delhi gang rape and murder:New Delhi;Battle of Mbwila:Uíge;Proclamation of the Republic of Turkey:Ankara;First voyage of James Cook:Plymouth;2025 Iberian Peninsula blackout:Madrid;Tunisian revolution:Sidi Bouzid;Champaran Satyagraha:Motihari;Cyclone Idai:Beira, Mozambique;Operation Rolling Thunder:Hanoi;Cyclone Amphan:Bakkhali;Royal Indian Navy mutiny:Mumbai;Meiji Restoration:Kyoto;Soyuz T-11:Baikonur Cosmodrome;Battle of Basantar:Shakargarh;1983–1985 famine in Ethiopia:Korem;Typhoon Haiyan:Tacloban;Java War:Yogyakarta;Apollo 11:Kennedy Space Center;Apollo 1:Cape Canaveral Space Force Station;Apollo–Soyuz:Kennedy Space Center;Battle of Zhuolu:Zhuolu County;Spanish flu:Fort Riley;World War II:Westerplatte;World War I:Belgrade;Vietnam War:Saigon;Korean War:Seoul;Cold War:Berlin;Indian independence movement:New Delhi;Partition of India:New Delhi;1987–1989 JVP insurrection:Colombo;Vostok 1:Baikonur Cosmodrome;Vostok 6:Baikonur Cosmodrome;Apollo 8:Kennedy Space Center;Apollo 13:Kennedy Space Center;Apollo 17:Kennedy Space Center;Chandrayaan-1:Satish Dhawan Space Centre;Chandrayaan-2:Satish Dhawan Space Centre;Chandrayaan-3:Satish Dhawan Space Centre;Mars Orbiter Mission:Satish Dhawan Space Centre;Aditya-L1:Satish Dhawan Space Centre;Rohini Satellite 1:Satish Dhawan Space Centre;Aryabhata (satellite):Kapustin Yar;2009 swine flu pandemic:Mexico City;Second Vatican Council:St. Peter's Basilica;First Vatican Council:St. Peter's Basilica;George Floyd protests:Minneapolis;Hurricane Irma:Barbuda;Reconquista:Covadonga;First Council of the Lateran:Lateran Palace;Second Council of the Lateran:Lateran Palace;Third Council of the Lateran:Lateran Palace;Fourth Council of the Lateran:Lateran Palace;Fifth Council of the Lateran:Lateran Palace;First Council of Lyon:Lyon;Fourth Council of Constantinople (Catholic Church):Istanbul;1972 visit by Richard Nixon to China:Beijing;Dersim massacre:Tunceli;Kazakh famine of 1930–1933:Kazakhstan;1990s North Korean famine:Hamhung;Hong Kong flu:Hong Kong;Persian Constitutional Revolution:Tehran;Myanmar civil war (2021–present):Naypyidaw;White Ship disaster:Barfleur;Vel' d'Hiv roundup:Paris;Road to Canossa:Canossa Castle;Alma-Ata Protocol:Almaty;Minsk Protocol:Minsk;2002–2004 SARS outbreak:Foshan;Nanchang Uprising:Nanchang;Geneva Conventions:Geneva;Boxer Protocol:Beijing;Hurricane Andrew:Homestead, Florida;Hurricane Ike:Galveston, Texas;Hurricane Wilma:Cozumel;Hurricane Michael:Mexico Beach, Florida;Hurricane Dorian:Marsh Harbour;Hurricane Milton:Siesta Key, Florida;Treaty of Gulistan:Gülüstan, Goranboy;Operation Ichi-Go:Zhengzhou;Battle of Vasylkiv:Vasylkiv;Finnish Declaration of Independence:Helsinki;Austrian Civil War:Vienna;2011 East Africa drought:Mogadishu;Second Taiwan Strait Crisis:Kinmen;Treaty of Campo Formio:Campoformido;Division of Korea:Seoul;Nazi seizure of power:Berlin;Japan–Korea Treaty of 1910:Seoul;Soviet famine of 1930–1933:Kharkiv;Madrid Conference of 1991:Madrid;Battle of the Caucasus:Mozdok;Endurance (1912 ship):Weddell Sea;Hague Conventions of 1899 and 1907:The Hague;Venera 7:Baikonur Cosmodrome;Luna 16:Baikonur Cosmodrome;Lunokhod 1:Baikonur Cosmodrome;Venera 9:Baikonur Cosmodrome;Mars 3:Baikonur Cosmodrome;Spirit (rover):Cape Canaveral Space Force Station;Opportunity (rover):Cape Canaveral Space Force Station;Peaceful Revolution:Leipzig;Cripps Mission:New Delhi;Simla Conference:Shimla;1946 Cabinet Mission to India:New Delhi;Gandhi–Irwin Pact:New Delhi;Swadeshi movement:Kolkata;Khilafat Movement:New Delhi;Ghadar Movement:Punjab, India;Santhal rebellion:Bhognadih;Bihar famine of 1966–1967:Patna;1974 railway strike in India:New Delhi
"""
AT = dict(x.strip().rsplit(":", 1) for x in PLACE.replace("\n", ";").split(";") if x.strip())
FREE = []
for x in INDEPENDENCE.replace("\n", " ").strip().split(";"):  # country (or its older article) : the city : day of independence
    a, b, c = x.strip().split(":"); name, _, page = a.partition(">"); FREE.append(f"{page or name} | t={re.sub(r' .country.$', '', name)} becomes independent ; d={c} ; p={b.split('>')[-1]} ; k=independence ; w=independence day freedom {name.lower()}")
PARTS.append("\n".join(FREE))
if __name__ == "__main__":
    rows = [l for part in PARTS for l in part.strip().split("\n")]; print(len(rows), "lines,", len({l.split(" | ")[0] for l in rows}), "articles")
