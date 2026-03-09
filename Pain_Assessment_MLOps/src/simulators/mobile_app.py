import random

def read():
    return {"MedicationIntake": random.choice([0,1]), "SelfReportedScore": random.uniform(0,10)}
