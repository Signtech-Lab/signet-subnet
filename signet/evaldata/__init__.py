"""Each round's evaluation data, as a validator receives and checks it.

* ``bundle``  the bundle format: manifest, commitment, every check a byte must pass
* ``sync``    watch each round's published commitment, sync its models, fetch its clips

The owner prepares and distributes the data; that code is the owner's and does
not live here. A validator only needs to know what a correct bundle is.
"""
