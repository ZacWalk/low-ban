@{
    schema = 1
    project = @{
        name = 'low-ban'
        type = 'gui'
        'default-target' = 'app'
    }
    dependencies = @{ owner = 'dd' }
    build = @{
        'x64-windows' = @{
            debug = 'debug'
            release = 'release'
        }
        'x64-linux' = @{
            debug = 'linux-debug'
            release = 'linux-release'
        }
    }
    targets = @(
        @{
            id = 'app'
            kind = 'gui'
            'cmake-target' = 'low-ban'
            'test-label' = 'low-ban'
            'debug-path' = 'exe/low-ban-64d{exe}'
            'release-path' = 'exe/low-ban-64{exe}'
            platforms = @('x64-windows')
        }
    )
    commands = @{
        evaluate = @{
            description = 'Score samples/*.png against H.264 at equal bytes and replay samples/*.mp4 and *.y4m clips. No camera needed; Linux, with no H.264 codec, scores low-ban alone and replays y4m clips only.'
            script = 'cmake/project-command.ps1'
            effects = 'read'
            'supports-dry-run' = $true
            'timeout-secs' = 1800
            parameters = @{
                config = @{ type = 'string'; default = 'release'; choices = @('debug', 'release') }
            }
        }
    }
}
