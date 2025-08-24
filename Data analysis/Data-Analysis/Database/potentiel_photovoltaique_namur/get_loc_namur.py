import csv

def get_all_location_namur():

    data = open("data_namur.csv","r")
    data = data.readlines()

    i = 1
    location = []
    loc_seen = []
    while i < len(data):
        line = data[i]
        loc = line.split(";")[0]
        if loc not in loc_seen:
            line = line.split(";")
            location.append((line[0],line[12]))
            loc_seen.append(loc)

        i += 1
    return location

print(get_all_location_namur())