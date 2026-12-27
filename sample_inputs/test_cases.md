
# Maintenance RAG Assistant - Test Cases

## Test 1: Conveyor Belt Inspection
Question:
How do I inspect a conveyor belt?

Expected:
Retrieve belt tension, belt surface and roller
alignment inspection instructions.

Expected Source:
maintenance_manual.txt

## Test 2: Conveyor Belt Vibration
Question:
What causes unusual conveyor belt vibration?

Expected:
Retrieve incorrect belt tension and misaligned
conveyor rollers.

Expected Source:
troubleshooting.txt

## Test 3: Conveyor Belt Slipping
Question:
Why is my conveyor belt slipping?

Expected:
Retrieve possible causes such as incorrect belt
tension and worn belt surface.

Expected Source:
troubleshooting.txt

## Test 4: Machine Noise
Question:
What causes unusual machine noise?

Expected:
Retrieve information about worn bearings,
misaligned rollers and insufficient lubrication.

Expected Source:
troubleshooting.txt

## Test 5: Before Equipment Repair
Question:
What should I do before repairing a machine?

Expected:
Retrieve equipment shutdown and approved
Lockout/Tagout safety instructions.

Expected Source:
machine_safety.txt

## Test 6: Electrical Safety
Question:
Who should perform electrical repairs?

Expected:
Retrieve the instruction that electrical inspection
and repair must be performed by authorized
and qualified personnel.

Expected Source:
machine_safety.txt

## Test 7: Motor Overheating
Question:
What are the possible causes of motor overheating?

Expected:
Retrieve excessive mechanical load,
ventilation problems and motor or electrical faults.

Expected Source:
troubleshooting.txt

## Test 8: Machine Not Starting
Question:
Why is my machine not starting?

Expected:
Retrieve power supply interruption, safety
interlock activation and electrical system fault.

Expected Source:
troubleshooting.txt

## Test 9: Sensor Calibration
Question:
What is the recommended procedure for
sensor calibration?

Expected:
State that sufficient information is unavailable
because the knowledge base does not contain
a sensor calibration procedure.

## Test 10: Unsupported General Question
Question:
Who invented the telephone?

Expected:
State that the maintenance knowledge base
does not provide sufficient information.
